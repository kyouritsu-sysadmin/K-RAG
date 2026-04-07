import os
import json
import logging
from pathlib import Path

from langchain_core.documents import Document
from dotenv import load_dotenv
from endpoints import rerank_documents
from tracing import get_langfuse, observe

load_dotenv()

RERANKER_TOP_K = int(os.getenv("RERANKER_TOP_K", "20"))
RERANKER_THRESHOLD = float(os.getenv("RERANKER_THRESHOLD", "0.55"))
# Set DEBUG_RERANKER=true to write score dumps to logs/; off by default.
_DEBUG_RERANKER = os.getenv("DEBUG_RERANKER", "false").lower() == "true"

_LOG_DIR = Path(__file__).resolve().parents[2] / "logs"

logger = logging.getLogger(__name__)


@observe(name="reranker", as_type="span")
def rerank(state: dict) -> dict:
    """
    LangGraph node: raw_query + retrieved_children → reranked_children.
    Uses the original raw_query as the reranking anchor (the reformulated
    variants were for recall expansion; the anchor is for precision scoring).
    """
    lf = get_langfuse()
    anchor_query = state.get("raw_query", "")
    children: list[Document] = state.get("retrieved_children", [])

    if lf:
        lf.update_current_span(input={"num_candidates": len(children)})

    if not children:
        logger.warning("No children to rerank.")
        return {"reranked_children": []}

    if not anchor_query:
        logger.error("raw_query is empty — cannot anchor the reranker.")
        return {"reranked_children": []}

    # 1. Score all candidates with the cross-encoder
    documents_text = [doc.page_content for doc in children]
    scores = rerank_documents(anchor_query, documents_text)

    if len(scores) != len(children):
        logger.error(
            "Score count mismatch: expected %d, received %d. Aborting rerank.",
            len(children), len(scores),
        )
        if lf:
            lf.update_current_span(level="ERROR", status_message="score_count_mismatch")
        return {"reranked_children": []}

    # Fallback: if the reranker API returned all zeros (network failure / bad response),
    # use cosine similarity so the pipeline can still produce results.
    if all(s == 0.0 for s in scores):
        logger.warning(
            "Reranker returned all-zero scores — falling back to cosine similarity ranking."
        )
        scores = [
            doc.metadata.get("cosine_similarity", 0.0) / 100.0
            for doc in children
        ]
        if lf:
            lf.update_current_span(
                level="WARNING", status_message="reranker_fallback_cosine"
            )

    # 2. Filter by threshold; collect debug data in a single pass
    debug_data: list[dict] = []
    scored_docs: list[Document] = []

    for doc, score in zip(children, scores):
        float_score = float(score)
        debug_data.append({
            "score": round(float_score, 4),
            "cosine": doc.metadata.get("cosine_similarity", 0),
            "file": doc.metadata.get("file_name", "N/A"),
        })
        if float_score >= RERANKER_THRESHOLD:
            doc.metadata["reranker_score"] = round(float_score, 4)
            scored_docs.append(doc)

    # 3. Optional debug dump — gated by DEBUG_RERANKER env var
    if _DEBUG_RERANKER:
        debug_data.sort(key=lambda x: x["score"], reverse=True)
        _write_debug_dump(debug_data)

    # 4. Sort and truncate to top-K
    scored_docs.sort(key=lambda d: d.metadata["reranker_score"], reverse=True)
    top_docs = scored_docs[:RERANKER_TOP_K]

    logger.info(
        "Reranker: %d candidates → %d above threshold → %d kept (top-%d).",
        len(children), len(scored_docs), len(top_docs), RERANKER_TOP_K,
    )

    _write_reranker_log(top_docs, len(children), len(scored_docs))

    if lf:
        lf.update_current_span(output={
            "num_candidates": len(children),
            "num_above_threshold": len(scored_docs),
            "num_kept": len(top_docs),
            "threshold": RERANKER_THRESHOLD,
        })
    return {"reranked_children": top_docs}


def _write_reranker_log(
    top_docs: list,
    num_candidates: int,
    num_above_threshold: int,
) -> None:
    """Writes the ranked list passed to the context stage to logs/reranker.json."""
    try:
        _LOG_DIR.mkdir(exist_ok=True)
        payload = {
            "threshold": RERANKER_THRESHOLD,
            "num_candidates": num_candidates,
            "num_above_threshold": num_above_threshold,
            "num_kept": len(top_docs),
            "documents": [
                {
                    "reranker_rank": rank + 1,
                    "reranker_score": doc.metadata.get("reranker_score"),
                    "cosine_similarity": doc.metadata.get("cosine_similarity"),
                    "file_name": doc.metadata.get("file_name", ""),
                    "parent_id": doc.metadata.get("parent_id", ""),
                    "content": doc.page_content,
                }
                for rank, doc in enumerate(top_docs)
            ],
        }
        with open(_LOG_DIR / "reranker.json", "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
    except OSError as exc:
        logger.warning("Could not write reranker log: %s", type(exc).__name__)


def _write_debug_dump(data: list[dict]) -> None:
    """Writes full candidate score data to logs/reranker_debug.json (debug mode only)."""
    try:
        _LOG_DIR.mkdir(exist_ok=True)
        debug_file = _LOG_DIR / "reranker_debug.json"
        with open(debug_file, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        logger.debug("Reranker debug dump written to logs/reranker_debug.json")
    except OSError as exc:
        logger.warning("Could not write reranker debug dump: %s", type(exc).__name__)
