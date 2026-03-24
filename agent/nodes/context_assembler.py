"""
Node 4: Context Assembler

Maps reranked child chunks to their full parent documents,
deduplicates, and enforces a token budget.
"""
import os
import json
import logging
from pathlib import Path

from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARENT_STORE_DIR = str(PROJECT_ROOT / os.getenv("PARENT_STORE_DIR", "database/parent_store"))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "28000"))

logger = logging.getLogger(__name__)


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: Japanese chars ~1.5 tokens each, ASCII words ~1 token."""
    japanese_chars = sum(1 for c in text if ord(c) > 127)
    ascii_words = len([w for w in text.split() if all(ord(c) < 128 for c in w)])
    return int(japanese_chars * 1.5 + ascii_words)


def _load_parent_doc(parent_id: str) -> Document | None:
    """
    Reads a parent document directly from the LocalFileStore on disk.
    
    The parent_store directory contains files named by parent_id,
    each storing a LangChain Document serialized as JSON with the structure:
    {"lc": 1, "type": "constructor", "kwargs": {"page_content": "...", "metadata": {...}}}
    """
    file_path = Path(PARENT_STORE_DIR) / parent_id
    if not file_path.exists():
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        kwargs = data.get("kwargs", {})
        page_content = kwargs.get("page_content", "")
        metadata = kwargs.get("metadata", {})
        return Document(page_content=page_content, metadata=metadata)
    except Exception as e:
        logger.warning("Failed to read parent %s: %s", parent_id[:8], e)
        return None


def assemble_context(state: dict) -> dict:
    """LangGraph node: reranked_children -> parent_documents."""
    reranked_children = state.get("reranked_children", [])

    if not reranked_children:
        logger.warning("No reranked children to assemble context from.")
        return {"parent_documents": []}

    seen_parents = set()
    ordered_parent_ids = []
    child_scores = {}

    for child in reranked_children:
        parent_id = child.metadata.get("parent_id")
        if parent_id and parent_id not in seen_parents:
            seen_parents.add(parent_id)
            ordered_parent_ids.append(parent_id)
            child_scores[parent_id] = child.metadata.get("reranker_score", 0)

    parent_documents = []
    for parent_id in ordered_parent_ids:
        parent_doc = _load_parent_doc(parent_id)
        if parent_doc:
            parent_doc.metadata["best_child_score"] = child_scores.get(parent_id, 0)
            parent_documents.append(parent_doc)

    parent_documents.sort(
        key=lambda d: d.metadata.get("best_child_score", 0),
        reverse=True,
    )

    total_tokens = 0
    trimmed_parents = []
    dropped = 0
    
    for doc in parent_documents:
        doc_tokens = _estimate_tokens(doc.page_content)
        
        if total_tokens + doc_tokens <= MAX_CONTEXT_TOKENS:
            trimmed_parents.append(doc)
            total_tokens += doc_tokens
        else:
            # If we haven't added ANY documents yet, and this single doc is too big,
            # we should truncate it rather than returning absolutely nothing.
            if total_tokens == 0:
                # Rough truncation: keep characters proportional to token budget limit
                char_limit = int((MAX_CONTEXT_TOKENS / doc_tokens) * len(doc.page_content))
                doc.page_content = doc.page_content[:char_limit] + "\n...[内容省略]..."
                trimmed_parents.append(doc)
                total_tokens += MAX_CONTEXT_TOKENS
                logger.warning(f"Document {doc.metadata.get('file_name', '')} is too large ({doc_tokens} tokens). Truncated to fit budget.")
            else:
                dropped += 1
                
    if dropped > 0:
        logger.info("Token budget reached (%d/%d). Dropped %d lower-priority parent(s).",
                    total_tokens, MAX_CONTEXT_TOKENS, dropped)

    logger.info("Context assembled: %d parent document(s), ~%d tokens",
                len(trimmed_parents), total_tokens)
    return {"parent_documents": trimmed_parents}
