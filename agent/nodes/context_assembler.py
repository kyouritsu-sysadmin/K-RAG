import os
import json
import logging
import concurrent.futures
from pathlib import Path
from typing import Any

import tiktoken
from pydantic import BaseModel, ValidationError
from langchain_core.documents import Document
from dotenv import load_dotenv

from tracing import get_langfuse, observe

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PARENT_STORE_DIR = Path(
    PROJECT_ROOT / os.getenv("PARENT_STORE_DIR", "database/parent_store")
).resolve()
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "28000"))

logger = logging.getLogger(__name__)

try:
    _TOKENIZER = tiktoken.get_encoding("cl100k_base")
except Exception:
    logger.warning("tiktoken encoding unavailable; falling back to estimation.")
    _TOKENIZER = None


# ── Pydantic schema for parent-document JSON files ───────────────────────────

class _ParentDocPayload(BaseModel):
    page_content: str = ""
    metadata: dict[str, Any] = {}


class _ParentDocFile(BaseModel):
    kwargs: _ParentDocPayload


# ── Helpers ───────────────────────────────────────────────────────────────────

def _count_tokens(text: str) -> int:
    """Accurate token counting with tiktoken; falls back to a rough estimate."""
    if _TOKENIZER:
        return len(_TOKENIZER.encode(text, disallowed_special=()))
    japanese_chars = sum(1 for c in text if ord(c) > 127)
    ascii_words = len([w for w in text.split() if all(ord(c) < 128 for c in w)])
    return int(japanese_chars * 1.5 + ascii_words)


def _safe_load_parent_doc(parent_id: str) -> Document | None:
    """
    Loads a parent document from the local store with two safeguards:

    1. Path traversal: resolves the final path and verifies it stays
       inside the allowed base directory before opening.
    2. Schema validation: the JSON content is validated against
       ``_ParentDocFile`` before use.
    """
    safe_filename = Path(parent_id).name          # strip any directory components
    file_path = (_PARENT_STORE_DIR / safe_filename).resolve()

    # ── Path traversal guard ──────────────────────────────────────────────────
    try:
        file_path.relative_to(_PARENT_STORE_DIR)
    except ValueError:
        logger.warning(
            "Path traversal attempt blocked for parent_id '%.64s'", parent_id
        )
        return None

    if not file_path.exists():
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "Failed to read/parse parent doc '%s': %s",
            safe_filename, type(exc).__name__,
        )
        return None

    # ── Schema validation ─────────────────────────────────────────────────────
    try:
        doc_data = _ParentDocFile.model_validate(raw)
    except ValidationError as exc:
        logger.warning(
            "Parent doc '%s' failed schema validation: %d error(s)",
            safe_filename, len(exc.errors()),
        )
        return None

    metadata = doc_data.kwargs.metadata.copy()
    metadata["parent_id"] = parent_id   # always present for downstream logic

    return Document(
        page_content=doc_data.kwargs.page_content,
        metadata=metadata,
    )


# ── Node ──────────────────────────────────────────────────────────────────────

@observe(name="context_assembler", as_type="span")
def assemble_context(state: dict) -> dict:
    """LangGraph node: reranked_children → context_documents."""
    lf = get_langfuse()
    reranked_children = state.get("reranked_children", [])

    if lf:
        lf.update_current_span(input={"num_reranked": len(reranked_children)})

    if not reranked_children:
        logger.warning("No reranked children to assemble context from.")
        return {"context_documents": []}

    # 1. Group children by parent_id; track best reranker score per parent
    parent_to_children: dict[str, list] = {}
    child_scores: dict[str, float] = {}

    for child in reranked_children:
        parent_id = child.metadata.get("parent_id")
        if not parent_id:
            continue
        if parent_id not in parent_to_children:
            parent_to_children[parent_id] = []
            child_scores[parent_id] = child.metadata.get("reranker_score", 0.0)
        parent_to_children[parent_id].append(child)

    # 2. Fetch all parent docs concurrently
    parent_docs: dict[str, Document] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        future_to_pid = {
            pool.submit(_safe_load_parent_doc, pid): pid
            for pid in parent_to_children
        }
        for future in concurrent.futures.as_completed(future_to_pid):
            pid = future_to_pid[future]
            try:
                doc = future.result()
            except Exception as exc:
                logger.warning(
                    "Unexpected error loading parent '%.32s': %s",
                    pid, type(exc).__name__,
                )
                doc = None
            if doc:
                doc.metadata["best_child_score"] = child_scores.get(pid, 0.0)
                parent_docs[pid] = doc

    # 3. Sort by best child score descending
    sorted_parents = sorted(
        parent_docs.values(),
        key=lambda d: d.metadata.get("best_child_score", 0.0),
        reverse=True,
    )

    # 4. Assemble within token budget; fall back to child chunks when a parent
    #    is too large to fit whole.
    total_tokens = 0
    final_documents: list[Document] = []
    dropped = 0

    for doc in sorted_parents:
        pid = doc.metadata["parent_id"]
        doc_tokens = _count_tokens(doc.page_content)

        if total_tokens + doc_tokens <= MAX_CONTEXT_TOKENS:
            final_documents.append(doc)
            total_tokens += doc_tokens
        else:
            logger.info(
                "Parent '%s' too large (%d tokens); falling back to child chunks.",
                pid, doc_tokens,
            )
            for child in parent_to_children.get(pid, []):
                child_tokens = _count_tokens(child.page_content)
                if total_tokens + child_tokens <= MAX_CONTEXT_TOKENS:
                    final_documents.append(child)
                    total_tokens += child_tokens
                else:
                    dropped += 1

    if dropped:
        logger.info(
            "Token budget reached (%d/%d tokens). Dropped %d low-priority item(s).",
            total_tokens, MAX_CONTEXT_TOKENS, dropped,
        )

    logger.info(
        "Context assembled: %d document(s), ~%d tokens.",
        len(final_documents), total_tokens,
    )

    if lf:
        lf.update_current_span(
            output={"num_documents": len(final_documents), "total_tokens": total_tokens}
        )
    return {"context_documents": final_documents}
