"""
Tests for agent/nodes/context_assembler.py

Covers:
- _safe_load_parent_doc: path traversal blocking, missing file, bad JSON,
  schema validation failure, successful load
- _count_tokens: tiktoken path and fallback
- assemble_context node: empty input, token budget enforcement
"""
import json
import os
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
from langchain_core.documents import Document

from agent.nodes.context_assembler import (
    _safe_load_parent_doc,
    _count_tokens,
    assemble_context,
    _PARENT_STORE_DIR,
)


# ── _safe_load_parent_doc ─────────────────────────────────────────────────────

class TestSafeLoadParentDoc:
    def _write_parent(self, tmp_path: Path, filename: str, payload: dict) -> None:
        (tmp_path / filename).write_text(json.dumps(payload), encoding="utf-8")

    def test_path_traversal_absolute_blocked(self, tmp_path):
        """An absolute path as parent_id must be blocked."""
        with patch("agent.nodes.context_assembler._PARENT_STORE_DIR", tmp_path.resolve()):
            result = _safe_load_parent_doc("/etc/passwd")
        assert result is None

    def test_path_traversal_dotdot_blocked(self, tmp_path):
        """A parent_id containing ../ must not escape the store directory."""
        with patch("agent.nodes.context_assembler._PARENT_STORE_DIR", tmp_path.resolve()):
            result = _safe_load_parent_doc("../../etc/passwd")
        assert result is None

    def test_nonexistent_file_returns_none(self, tmp_path):
        with patch("agent.nodes.context_assembler._PARENT_STORE_DIR", tmp_path.resolve()):
            result = _safe_load_parent_doc("does_not_exist.json")
        assert result is None

    def test_malformed_json_returns_none(self, tmp_path):
        bad_file = tmp_path / "bad.json"
        bad_file.write_text("NOT JSON {{{", encoding="utf-8")
        with patch("agent.nodes.context_assembler._PARENT_STORE_DIR", tmp_path.resolve()):
            result = _safe_load_parent_doc("bad.json")
        assert result is None

    def test_missing_kwargs_key_returns_none(self, tmp_path):
        """JSON without a 'kwargs' key must fail Pydantic validation."""
        bad_file = tmp_path / "bad_schema.json"
        bad_file.write_text(json.dumps({"wrong_key": {}}), encoding="utf-8")
        with patch("agent.nodes.context_assembler._PARENT_STORE_DIR", tmp_path.resolve()):
            result = _safe_load_parent_doc("bad_schema.json")
        assert result is None

    def test_valid_document_loaded_correctly(self, tmp_path):
        payload = {
            "kwargs": {
                "page_content": "営業部のアクションプランデータ。",
                "metadata": {"file_name": "01-営業部.xlsx", "header_1": "営業部"},
            }
        }
        self._write_parent(tmp_path, "parent_001.json", payload)
        with patch("agent.nodes.context_assembler._PARENT_STORE_DIR", tmp_path.resolve()):
            result = _safe_load_parent_doc("parent_001.json")
        assert result is not None
        assert result.page_content == "営業部のアクションプランデータ。"
        assert result.metadata["file_name"] == "01-営業部.xlsx"
        assert result.metadata["parent_id"] == "parent_001.json"

    def test_parent_id_always_set_in_metadata(self, tmp_path):
        """parent_id must be injected into metadata regardless of the file content."""
        payload = {"kwargs": {"page_content": "text", "metadata": {}}}
        self._write_parent(tmp_path, "p.json", payload)
        with patch("agent.nodes.context_assembler._PARENT_STORE_DIR", tmp_path.resolve()):
            result = _safe_load_parent_doc("p.json")
        assert result.metadata["parent_id"] == "p.json"


# ── _count_tokens ─────────────────────────────────────────────────────────────

class TestCountTokens:
    def test_empty_string_returns_zero_or_low(self):
        assert _count_tokens("") == 0

    def test_ascii_text_returns_positive(self):
        count = _count_tokens("hello world this is a test sentence")
        assert count > 0

    def test_japanese_text_returns_positive(self):
        count = _count_tokens("日本語のテキストに対してトークン数を計測します。")
        assert count > 0

    def test_fallback_without_tiktoken(self):
        with patch("agent.nodes.context_assembler._TOKENIZER", None):
            count = _count_tokens("hello world 日本語 テスト")
        assert count > 0


# ── assemble_context node ─────────────────────────────────────────────────────

class TestAssembleContext:
    def test_empty_children_returns_empty(self):
        result = assemble_context({"reranked_children": []})
        assert result == {"context_documents": []}

    def test_missing_parent_id_children_skipped(self):
        """Children with no parent_id metadata must be silently skipped."""
        doc = Document(page_content="text", metadata={})   # no parent_id
        with patch("agent.nodes.context_assembler._safe_load_parent_doc") as mock_load:
            result = assemble_context({"reranked_children": [doc]})
        mock_load.assert_not_called()
        assert result["context_documents"] == []

    def test_token_budget_limits_documents(self, tmp_path):
        """Documents exceeding the budget must be dropped or truncated to child chunks."""
        long_text = "あ" * 2000   # large enough to consume a portion of budget
        children = [
            Document(
                page_content=long_text[:100],
                metadata={"parent_id": f"p_{i}.json", "reranker_score": 0.9 - i * 0.1},
            )
            for i in range(5)
        ]
        parent_payload = {
            "kwargs": {"page_content": long_text, "metadata": {"file_name": "f.xlsx"}}
        }
        # Write all 5 parent docs
        for i in range(5):
            (tmp_path / f"p_{i}.json").write_text(
                json.dumps(parent_payload), encoding="utf-8"
            )

        with patch("agent.nodes.context_assembler._PARENT_STORE_DIR", tmp_path.resolve()), \
             patch("agent.nodes.context_assembler.MAX_CONTEXT_TOKENS", 100):
            result = assemble_context({"reranked_children": children})

        # With a tiny budget, not all 5 parents can fit
        assert len(result["context_documents"]) < 5

    def test_parent_load_failure_excluded_gracefully(self, tmp_path):
        """A parent that cannot be loaded must not crash the pipeline."""
        child = Document(
            page_content="chunk",
            metadata={"parent_id": "missing.json", "reranker_score": 0.8},
        )
        with patch("agent.nodes.context_assembler._PARENT_STORE_DIR", tmp_path.resolve()):
            result = assemble_context({"reranked_children": [child]})
        # missing.json doesn't exist → no documents in context
        assert result["context_documents"] == []
