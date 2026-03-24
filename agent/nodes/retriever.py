"""
Node 2: Vector Search Retriever

Queries ChromaDB with cosine similarity and optional metadata filtering.
"""
import os
import logging
from pathlib import Path

import chromadb
import ollama
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_PERSIST_DIR = str(PROJECT_ROOT / os.getenv("CHROMA_PERSIST_DIR", "database/chroma_db"))
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "manufacturing_chunks")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
VECTOR_SEARCH_K = int(os.getenv("VECTOR_SEARCH_K", "20"))

logger = logging.getLogger(__name__)


def _build_where_filter(metadata_filters: dict | None) -> dict | None:
    """Translates extracted filters into ChromaDB where-clause format."""
    if not metadata_filters:
        return None

    conditions = []

    department = metadata_filters.get("department")
    if department and isinstance(department, str):
        conditions.append({"file_name": {"$contains": department}})

    year = metadata_filters.get("year")
    if year and isinstance(year, int):
        conditions.append({"file_name": {"$contains": str(year)}})

    if len(conditions) == 0:
        return None
    elif len(conditions) == 1:
        return conditions[0]
    else:
        return {"$and": conditions}


def _get_collection():
    """Returns the ChromaDB collection handle."""
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return client.get_collection(name=CHROMA_COLLECTION)


def retrieve(state: dict) -> dict:
    """LangGraph node: refined_query + metadata_filters -> retrieved_children."""
    refined_query = state.get("refined_query", state.get("raw_query", ""))
    metadata_filters = state.get("metadata_filters")

    response = ollama.embed(model=EMBEDDING_MODEL, input=refined_query)
    query_embedding = response["embeddings"][0]

    where_filter = _build_where_filter(metadata_filters)
    collection = _get_collection()

    query_kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": VECTOR_SEARCH_K,
        "include": ["documents", "metadatas", "distances"],
    }
    if where_filter:
        query_kwargs["where"] = where_filter

    try:
        results = collection.query(**query_kwargs)
        
        # Check if the filtered query returned zero results
        if where_filter and (not results or not results.get("ids") or len(results["ids"]) == 0 or len(results["ids"][0]) == 0):
            logger.warning("Filtered query returned 0 results. Retrying without filters to ensure broad recall.")
            query_kwargs.pop("where", None)
            where_filter = None
            results = collection.query(**query_kwargs)

    except Exception as e:
        logger.warning("Filtered query failed (%s), retrying without filters.", e)
        query_kwargs.pop("where", None)
        where_filter = None
        results = collection.query(**query_kwargs)

    children = []
    if results and results["ids"] and results["ids"][0]:
        for i in range(len(results["ids"][0])):
            meta = results["metadatas"][0][i] if results["metadatas"] else {}
            content = results["documents"][0][i] if results["documents"] else ""
            distance = results["distances"][0][i] if results["distances"] else 1.0

            meta["cosine_similarity"] = round((1 - distance) * 100, 2)
            meta["retrieval_rank"] = i + 1
            children.append(Document(page_content=content, metadata=meta))

    logger.info("Retrieved %d children%s", len(children), " (filtered)" if where_filter else "")
    return {"retrieved_children": children}
