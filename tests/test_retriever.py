"""
Tests for agent/nodes/retriever.py

Covers:
- _build_where_filter: all filter combinations
- retrieve node: empty queries, embedding failure, deduplication, filter retry
"""
from unittest.mock import patch, MagicMock

import pytest
from langchain_core.documents import Document

from agent.nodes.retriever import _build_where_filter, retrieve


# ── _build_where_filter ───────────────────────────────────────────────────────

class TestBuildWhereFilter:
    def test_none_filters_returns_none(self):
        assert _build_where_filter(None) is None

    def test_empty_dict_returns_none(self):
        assert _build_where_filter({}) is None

    def test_year_only(self):
        result = _build_where_filter({"year": 2024})
        assert result == {"file_name": {"$contains": "2024"}}

    def test_department_only(self):
        result = _build_where_filter({"department": "営業部"})
        assert result == {"file_name": {"$contains": "営業部"}}

    def test_both_year_and_department(self):
        result = _build_where_filter({"year": 2024, "department": "営業部"})
        assert result is not None
        assert "$and" in result
        conditions = result["$and"]
        assert {"file_name": {"$contains": "2024"}} in conditions
        assert {"file_name": {"$contains": "営業部"}} in conditions

    def test_non_string_department_ignored(self):
        result = _build_where_filter({"department": 123})
        assert result is None

    def test_non_int_year_ignored(self):
        result = _build_where_filter({"year": "2024"})
        assert result is None

    def test_month_only_returns_none(self):
        # month is not used as a file-name filter
        assert _build_where_filter({"month": 5}) is None


# ── retrieve node ─────────────────────────────────────────────────────────────

class TestRetrieveNode:
    def _chroma_result(self, n: int = 2):
        """Builds a minimal ChromaDB result dict with n chunks."""
        return {
            "ids": [[f"chunk_{i}" for i in range(n)]],
            "documents": [[f"ドキュメント {i}" for i in range(n)]],
            "metadatas": [[{"file_name": f"doc_{i}.xlsx", "parent_id": f"p_{i}"} for i in range(n)]],
            "distances": [[0.1 + i * 0.05 for i in range(n)]],
        }

    def test_empty_refined_queries_falls_back_to_raw(self):
        """When refined_queries=[], the retriever should still use raw_query."""
        state = {"raw_query": "営業データ", "refined_queries": [], "metadata_filters": None}
        with patch("agent.nodes.retriever.ollama.embed") as mock_embed, \
             patch("agent.nodes.retriever._get_collection") as mock_col:
            mock_embed.return_value = {"embeddings": [[0.1] * 10]}
            mock_col.return_value.query.return_value = self._chroma_result(2)
            result = retrieve(state)
        assert len(result["retrieved_children"]) == 2

    def test_all_embeddings_fail_returns_empty(self):
        state = {"raw_query": "q", "refined_queries": ["q"], "metadata_filters": None}
        with patch("agent.nodes.retriever.ollama.embed", side_effect=Exception("embed error")):
            result = retrieve(state)
        assert result["retrieved_children"] == []

    def test_deduplication_keeps_best_distance(self):
        """Duplicate chunk_ids across two query embeddings — keep the better score."""
        raw_result = {
            "ids": [["chunk_A", "chunk_B"], ["chunk_A", "chunk_C"]],
            "documents": [["text A", "text B"], ["text A again", "text C"]],
            "metadatas": [[{"file_name": "f.xlsx", "parent_id": "p1"}, {"file_name": "f.xlsx", "parent_id": "p1"}],
                          [{"file_name": "f.xlsx", "parent_id": "p1"}, {"file_name": "f.xlsx", "parent_id": "p1"}]],
            "distances": [[0.2, 0.3], [0.05, 0.4]],   # chunk_A appears twice; 0.05 is better
        }
        state = {
            "raw_query": "q",
            "refined_queries": ["q1", "q2"],
            "metadata_filters": None,
        }
        with patch("agent.nodes.retriever.ollama.embed") as mock_embed, \
             patch("agent.nodes.retriever._get_collection") as mock_col:
            mock_embed.side_effect = [
                {"embeddings": [[0.1] * 10]},
                {"embeddings": [[0.2] * 10]},
            ]
            mock_col.return_value.query.return_value = raw_result
            result = retrieve(state)
        ids = [d.metadata.get("retrieval_rank") for d in result["retrieved_children"]]
        # 3 unique chunks: A, B, C
        assert len(result["retrieved_children"]) == 3
        # chunk_A should have distance 0.05 → cosine_similarity = (1-0.05)*100 = 95.0
        chunk_a = next(d for d in result["retrieved_children"] if d.page_content in ("text A", "text A again"))
        assert chunk_a.metadata["cosine_similarity"] == pytest.approx(95.0)

    def test_filtered_retry_on_zero_results(self):
        """If filtered query returns empty, node must retry without filter."""
        state = {
            "raw_query": "データ",
            "refined_queries": ["データ"],
            "metadata_filters": {"year": 2024},
        }
        empty_result = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
        real_result = self._chroma_result(1)

        with patch("agent.nodes.retriever.ollama.embed") as mock_embed, \
             patch("agent.nodes.retriever._get_collection") as mock_col:
            mock_embed.return_value = {"embeddings": [[0.1] * 10]}
            # First call (filtered) → empty; second call (no filter) → real result
            mock_col.return_value.query.side_effect = [empty_result, real_result]
            result = retrieve(state)

        assert len(result["retrieved_children"]) == 1
        assert mock_col.return_value.query.call_count == 2
