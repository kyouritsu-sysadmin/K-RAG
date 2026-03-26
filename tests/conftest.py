"""
Shared pytest fixtures for the RAG pipeline test suite.
"""
import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

# Make the rag/ package root importable from the tests/ directory
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


# ── Document fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def sample_doc() -> Document:
    return Document(
        page_content="共立電機製作所の2024年度 営業部アクションプランの詳細データ。売上目標: 120億円。",
        metadata={
            "file_name": "01-営業部.xlsx",
            "header_1": "営業部",
            "header_2": "月次レポート",
            "folder_directory": "共立電機製作所/",
            "page_number": "",
            "parent_id": "parent_001.json",
            "reranker_score": 0.87,
            "cosine_similarity": 92.3,
        },
    )


@pytest.fixture
def sample_docs() -> list[Document]:
    """Three documents with distinct parent IDs for assembly tests."""
    return [
        Document(
            page_content=f"部門{i}のデータ。製造実績: {1000 * i}個。品質: 99.{i}%。詳細は次の通りです。" * 5,
            metadata={
                "file_name": f"0{i}-dept.xlsx",
                "header_1": f"部門{i}",
                "parent_id": f"parent_00{i}.json",
                "reranker_score": round(0.95 - i * 0.05, 2),
                "cosine_similarity": round(90 - i * 2, 1),
            },
        )
        for i in range(1, 4)
    ]


@pytest.fixture
def minimal_state(sample_doc) -> dict:
    """A minimal AgentState dict sufficient for most node tests."""
    return {
        "raw_query": "2024年の営業部の受注実績は?",
        "refined_queries": ["営業部 受注実績 2024年"],
        "metadata_filters": {"year": 2024, "department": "営業部"},
        "retrieved_children": [sample_doc],
        "reranked_children": [sample_doc],
        "context_documents": [sample_doc],
        "final_answer": "",
        "citations": [],
        "error_message": None,
    }
