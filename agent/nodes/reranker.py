"""
Node 3: Cross-Encoder Reranker

Re-scores retrieved children using a cross-encoder that evaluates
query-document pairs jointly for improved ranking accuracy.
"""
import os
import json
import logging

from langchain_core.documents import Document
from dotenv import load_dotenv
from endpoints import hf_rerank

load_dotenv()

RERANKER_TOP_K = int(os.getenv("RERANKER_TOP_K", "20"))
RERANKER_THRESHOLD = float(os.getenv("RERANKER_THRESHOLD", "0.55"))

logger = logging.getLogger(__name__)


def rerank(state: dict) -> dict:
    """LangGraph node: refined_query + retrieved_children -> reranked_children."""
    refined_query = state.get("refined_query", state.get("raw_query", ""))
    children = state.get("retrieved_children", [])

    if not children:
        logger.warning("No children to rerank.")
        return {"reranked_children": []}

    documents_text = [doc.page_content for doc in children]
    scores = hf_rerank(refined_query, documents_text)

    # Dump all 20 candidates to a JSON file for the user to review
    debug_data = []
    
    scored_docs = []
    for doc, score in zip(children, scores):
        float_score = float(score)
        
        # Save to debug data BEFORE applying threshold
        debug_data.append({
            "score": round(float_score, 4),
            "original_cosine": doc.metadata.get("cosine_similarity", 0),
            "file_name": doc.metadata.get("file_name", "N/A"),
            "content": doc.page_content,
        })
        
        if float_score >= RERANKER_THRESHOLD:
            doc.metadata["reranker_score"] = round(float_score, 4)
            scored_docs.append(doc)

    # Sort debug data by score descending and write it out
    debug_data.sort(key=lambda x: x["score"], reverse=True)
    debug_file = os.path.join(os.path.dirname(__file__), "..", "..", "reranker_debug.json")
    try:
        with open(debug_file, "w", encoding="utf-8") as f:
            json.dump(debug_data, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved {len(debug_data)} candidate scores to {debug_file} for inspection.")
    except Exception as e:
        logger.warning(f"Could not save reranker debug file: {e}")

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
