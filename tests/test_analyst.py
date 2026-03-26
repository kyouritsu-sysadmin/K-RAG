"""
Tests for agent/nodes/analyst.py

Covers:
- _build_context_and_citations: empty docs, deduplication, [Doc X] labelling
- analyze node: empty context early-exit, context-guardrail block,
  successful generation, citation structure
"""
from unittest.mock import patch

import pytest
from langchain_core.documents import Document

from agent.nodes.analyst import _build_context_and_citations, analyze
from agent.prompts import NO_RESULTS_RESPONSE


# ── _build_context_and_citations ─────────────────────────────────────────────

class TestBuildContextAndCitations:
    def test_empty_docs_returns_empty(self):
        ctx, cites = _build_context_and_citations([])
        assert ctx == ""
        assert cites == []

    def test_single_doc_gets_doc1_label(self):
        doc = Document(
            page_content="本文テキスト",
            metadata={"file_name": "01-営業部.xlsx", "header_1": "営業部",
                      "header_2": "", "page_number": "", "folder_directory": ""},
        )
        ctx, cites = _build_context_and_citations([doc])
        assert "[Doc 1]" in ctx
        assert "01-営業部.xlsx" in ctx
        assert len(cites) == 1
        assert cites[0]["doc_id"] == "[Doc 1]"
        assert cites[0]["file_name"] == "01-営業部.xlsx"

    def test_section_path_built_from_headers(self):
        doc = Document(
            page_content="x",
            metadata={"file_name": "f.xlsx", "header_1": "部門A",
                      "header_2": "月次", "page_number": "", "folder_directory": ""},
        )
        ctx, cites = _build_context_and_citations([doc])
        assert "部門A > 月次" in ctx
        assert cites[0]["section"] == "部門A > 月次"

    def test_duplicate_sections_deduplicated_in_citations(self):
        """Two chunks from the same file/section produce only one citation entry."""
        meta = {"file_name": "f.xlsx", "header_1": "A", "header_2": "",
                "page_number": "", "folder_directory": ""}
        docs = [
            Document(page_content="chunk 1", metadata=meta),
            Document(page_content="chunk 2", metadata=meta),
        ]
        _, cites = _build_context_and_citations(docs)
        assert len(cites) == 1   # deduplicated

    def test_multiple_docs_separated_by_divider(self):
        docs = [
            Document(page_content="内容A",
                     metadata={"file_name": "A.xlsx", "header_1": "", "header_2": "",
                                "page_number": "", "folder_directory": ""}),
            Document(page_content="内容B",
                     metadata={"file_name": "B.xlsx", "header_1": "", "header_2": "",
                                "page_number": "", "folder_directory": ""}),
        ]
        ctx, cites = _build_context_and_citations(docs)
        assert "---" in ctx
        assert len(cites) == 2


# ── analyze node ─────────────────────────────────────────────────────────────

class TestAnalyzeNode:
    def _state(self, docs: list) -> dict:
        return {"raw_query": "営業部の2024年受注実績は?", "context_documents": docs}

    def test_empty_context_returns_no_results(self):
        result = analyze(self._state([]))
        assert result["final_answer"] == NO_RESULTS_RESPONSE
        assert result["citations"] == []

    def test_context_guardrail_inadequate_returns_no_results(self):
        """A context string shorter than 100 chars triggers the guardrail."""
        doc = Document(
            page_content="短",   # single character — way below the 100-char minimum
            metadata={"file_name": "f.xlsx", "header_1": "", "header_2": "",
                      "page_number": "", "folder_directory": ""},
        )
        result = analyze(self._state([doc]))
        assert result["final_answer"] == NO_RESULTS_RESPONSE
        assert result["citations"] == []

    def test_llm_called_with_adequate_context(self):
        """With adequate context the LLM is invoked and its answer returned."""
        doc = Document(
            page_content="営業部の2024年4月の受注実績は4,500件で前年比110%です。" * 5,
            metadata={"file_name": "営業部.xlsx", "header_1": "営業部",
                      "header_2": "", "page_number": "1", "folder_directory": "test/"},
        )
        with patch("agent.nodes.analyst.hf_chat_completion") as mock_llm:
            mock_llm.return_value = {"message": {"content": "受注実績は4,500件です [Doc 1]。"}}
            result = analyze(self._state([doc]))

        assert result["final_answer"] == "受注実績は4,500件です [Doc 1]。"
        assert len(result["citations"]) == 1
        mock_llm.assert_called_once()

    def test_llm_error_propagates_error_message(self):
        """If the LLM endpoint returns an error message, it should still be surfaced
        as the final_answer (the pipeline doesn't mask LLM error responses here —
        masking happens in endpoints.py)."""
        doc = Document(
            page_content="x" * 200,
            metadata={"file_name": "f.xlsx", "header_1": "", "header_2": "",
                      "page_number": "", "folder_directory": ""},
        )
        with patch("agent.nodes.analyst.hf_chat_completion") as mock_llm:
            mock_llm.return_value = {
                "message": {"content": "エラーが発生しました。しばらくしてからもう一度お試しください。"}
            }
            result = analyze(self._state([doc]))
        assert result["final_answer"] != ""
        assert result["final_answer"] != NO_RESULTS_RESPONSE

    def test_citation_structure(self):
        """Each citation dict must contain the required keys."""
        doc = Document(
            page_content="詳細なデータが含まれています。" * 10,
            metadata={"file_name": "data.xlsx", "header_1": "部門",
                      "header_2": "月次", "page_number": "3",
                      "folder_directory": "company/"},
        )
        with patch("agent.nodes.analyst.hf_chat_completion") as mock_llm:
            mock_llm.return_value = {"message": {"content": "回答 [Doc 1]"}}
            result = analyze(self._state([doc]))

        cite = result["citations"][0]
        for key in ("doc_id", "file_name", "section", "page", "folder"):
            assert key in cite, f"Missing citation key: {key}"
        assert cite["file_name"] == "data.xlsx"
        assert cite["section"] == "部門 > 月次"
