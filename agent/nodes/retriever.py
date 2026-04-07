import os
import json
import asyncio
import logging
from pathlib import Path
import chromadb
import ollama
from langchain_core.documents import Document
from dotenv import load_dotenv

from tracing import get_langfuse, observe

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_PERSIST_DIR = str(PROJECT_ROOT / os.getenv("CHROMA_PERSIST_DIR", "database/chroma_db"))
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "manufacturing_chunks")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
VECTOR_SEARCH_K = int(os.getenv("VECTOR_SEARCH_K", "10"))

_LOG_DIR = PROJECT_ROOT / "logs"

logger = logging.getLogger(__name__)


def _write_retrieval_log(
    documents: list,
    refined_queries: list,
    metadata_filters,
) -> None:
    try:
        _LOG_DIR.mkdir(exist_ok=True)
        payload = {
            "refined_queries": refined_queries,
            "metadata_filters": metadata_filters,
            "num_retrieved": len(documents),
            "documents": [
                {
                    "retrieval_rank": doc.metadata.get("retrieval_rank"),
                    "cosine_similarity": doc.metadata.get("cosine_similarity"),
                    "file_name": doc.metadata.get("file_name", ""),
                    "parent_id": doc.metadata.get("parent_id", ""),
                    "content": doc.page_content,
                }
                for doc in documents
            ],
        }
        with open(_LOG_DIR / "retrieval.json", "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
    except OSError as exc:
        logger.warning("Could not write retrieval log: %s", type(exc).__name__)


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

def _embed_query(query: str) -> list | None:
    """Embeds a single query string via Ollama. Returns None on failure."""
    try:
        response = ollama.embed(model=EMBEDDING_MODEL, input=query)
        emb = response.get("embeddings", [response.get("embedding")])[0]
        return emb if emb else None
    except Exception as exc:
        logger.error("Failed to embed query '%s…': %s", query[:40], type(exc).__name__)
        return None

@observe(name="retriever", as_type="retriever")
def retrieve(state: dict) -> dict:
    """LangGraph node: refined_queries + metadata_filters -> retrieved_children."""

    lf = get_langfuse()

    # 1. Pull the list of queries from state (fallback to raw_query if missing)
    raw_query = state.get("raw_query", "")
    refined_queries = state.get("refined_queries") or [raw_query]
    metadata_filters = state.get("metadata_filters")

    if lf:
        lf.update_current_span(
            input={"num_queries": len(refined_queries), "metadata_filters": metadata_filters}
        )

    # 2. Embed ALL query variations concurrently via a thread pool
    #    (Ollama is a local HTTP server; sequential calls waste wall-clock time)
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

    async def _embed_all():
        tasks = [
            asyncio.to_thread(_embed_query, q)
            for q in refined_queries
        ]
        return await asyncio.gather(*tasks)

    raw_embeddings = loop.run_until_complete(_embed_all()) if not loop.is_running() else [
        _embed_query(q) for q in refined_queries
    ]
    query_embeddings = [e for e in raw_embeddings if e is not None]

    # Fallback if all embeddings fail
    if not query_embeddings:
        logger.warning("All embeddings failed. Cannot retrieve documents.")
        if lf:
            lf.update_current_span(
                output={"num_retrieved": 0},
                level="WARNING",
                status_message="all_embeddings_failed",
            )
        return {"retrieved_children": []}

    where_filter = _build_where_filter(metadata_filters)
    collection = _get_collection()

    # 3. Query ChromaDB with multiple embeddings at once
    query_kwargs = {
        "query_embeddings": query_embeddings,
        "n_results": VECTOR_SEARCH_K, # This gets K results PER query
        "include": ["documents", "metadatas", "distances"],
    }
    if where_filter:
        query_kwargs["where"] = where_filter

    try:
        results = collection.query(**query_kwargs)
        
        # Check if the filtered query returned zero results across ALL queries
        has_results = results and results.get("ids") and any(len(ids) > 0 for ids in results["ids"])
        
        if where_filter and not has_results:
            logger.warning("Filtered queries returned 0 results. Retrying without filters.")
            query_kwargs.pop("where", None)
            where_filter = None
            results = collection.query(**query_kwargs)

    except Exception as e:
        logger.warning("Filtered query failed (%s); retrying without filters.", type(e).__name__)
        query_kwargs.pop("where", None)
        where_filter = None
        results = collection.query(**query_kwargs)

    # 4. Deduplicate and Merge Results
    # Because multiple queries might return the same chunk, we need to deduplicate 
    # and keep the version with the best (lowest) distance score.
    unique_chunks = {}
    
    if results and results.get("ids"):
        # Chroma returns lists of lists when given multiple query embeddings
        for q_idx in range(len(results["ids"])):
            for c_idx in range(len(results["ids"][q_idx])):
                chunk_id = results["ids"][q_idx][c_idx]
                distance = results["distances"][q_idx][c_idx]
                
                # If we haven't seen this chunk, or if this query found it with a better score
                if chunk_id not in unique_chunks or distance < unique_chunks[chunk_id]["distance"]:
                    unique_chunks[chunk_id] = {
                        "content": results["documents"][q_idx][c_idx],
                        "metadata": results["metadatas"][q_idx][c_idx] or {},
                        "distance": distance
                    }

    # 5. Format into Langchain Documents and sort by best distance
    sorted_unique_chunks = sorted(unique_chunks.values(), key=lambda x: x["distance"])
    
    children = []
    for rank, chunk_data in enumerate(sorted_unique_chunks):
        meta = chunk_data["metadata"]
        dist = chunk_data["distance"]
        
        meta["cosine_similarity"] = round((1 - dist) * 100, 2)
        meta["retrieval_rank"] = rank + 1
        
        children.append(Document(page_content=chunk_data["content"], metadata=meta))

    logger.info("Retrieved %d unique children from %d query variations%s",
                len(children), len(query_embeddings), " (filtered)" if where_filter else "")

    _write_retrieval_log(children, refined_queries, metadata_filters)

    if lf:
        lf.update_current_span(output={"num_retrieved": len(children)})
    return {"retrieved_children": children}