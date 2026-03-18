"""
Node 3: Cross-Encoder Reranker

Re-scores retrieved children using a cross-encoder that evaluates
query-document pairs jointly for improved ranking accuracy.
"""
import logging

from langchain_core.documents import Document
from config import RERANKER_MODEL, RERANKER_TOP_K, RERANKER_THRESHOLD

logger = logging.getLogger(__name__)

_reranker = None


def _get_reranker():
    """Lazily loads and caches the cross-encoder model."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        logger.info("Loading reranker model: %s", RERANKER_MODEL)
        _reranker = CrossEncoder(RERANKER_MODEL)
        logger.info("Reranker model loaded.")
    return _reranker


def rerank(state: dict) -> dict:
    """LangGraph node: refined_query + retrieved_children -> reranked_children."""
    refined_query = state.get("refined_query", state.get("raw_query", ""))
    children = state.get("retrieved_children", [])

    if not children:
        logger.warning("No children to rerank.")
        return {"reranked_children": []}

    model = _get_reranker()
    pairs = [(refined_query, doc.page_content) for doc in children]
    scores = model.predict(pairs)

    scored_docs = []
    for doc, score in zip(children, scores):
        float_score = float(score)
        if float_score >= RERANKER_THRESHOLD:
            doc.metadata["reranker_score"] = round(float_score, 4)
            scored_docs.append(doc)

    scored_docs.sort(key=lambda d: d.metadata["reranker_score"], reverse=True)
    top_docs = scored_docs[:RERANKER_TOP_K]

    logger.info(
        "Reranker: %d candidates -> %d above threshold -> %d kept",
        len(children), len(scored_docs), len(top_docs),
    )
    for i, doc in enumerate(top_docs):
        logger.debug(
            "  #%d score=%.4f file=%s", i + 1,
            doc.metadata["reranker_score"],
            doc.metadata.get("file_name", "N/A"),
        )

    return {"reranked_children": top_docs}
