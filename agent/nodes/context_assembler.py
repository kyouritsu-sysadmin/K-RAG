import os
import json
import logging
import concurrent.futures
from pathlib import Path
import tiktoken # Run: pip install tiktoken

from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARENT_STORE_DIR = str(PROJECT_ROOT / os.getenv("PARENT_STORE_DIR", "database/parent_store"))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "28000"))

logger = logging.getLogger(__name__)

# Initialize tokenizer globally so it doesn't reload on every function call
# Adjust the encoding name based on your LLM (e.g., "cl100k_base" for OpenAI models)
try:
    TOKENIZER = tiktoken.get_encoding("cl100k_base")
except Exception as e:
    logger.warning("Failed to load tiktoken encoding. Falling back to rough estimation.")
    TOKENIZER = None

def _count_tokens(text: str) -> int:
    """Accurate token counting using tiktoken, with a fallback."""
    if TOKENIZER:
        return len(TOKENIZER.encode(text, disallowed_special=()))
    
    # Fallback to your original logic if tiktoken fails
    japanese_chars = sum(1 for c in text if ord(c) > 127)
    ascii_words = len([w for w in text.split() if all(ord(c) < 128 for c in w)])
    return int(japanese_chars * 1.5 + ascii_words)


def _safe_load_parent_doc(parent_id: str) -> Document | None:
    """Safely reads a parent doc, preventing path traversal."""
    # Ensure parent_id is just a filename, not a path
    safe_filename = Path(parent_id).name 
    file_path = Path(PARENT_STORE_DIR) / safe_filename
    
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
        logger.warning("Failed to read parent %s: %s", safe_filename[:8], e)
        return None


def assemble_context(state: dict) -> dict:
    """LangGraph node: reranked_children -> parent_documents."""
    reranked_children = state.get("reranked_children", [])

    if not reranked_children:
        logger.warning("No reranked children to assemble context from.")
        return {"parent_documents": []}

    # 1. Group children by parent and track best scores
    parent_to_children = {}
    child_scores = {}
    
    for child in reranked_children:
        parent_id = child.metadata.get("parent_id")
        if not parent_id:
            continue
            
        if parent_id not in parent_to_children:
            parent_to_children[parent_id] = []
            # Store highest score (assuming children arrived sorted by rank)
            child_scores[parent_id] = child.metadata.get("reranker_score", 0)
            
        parent_to_children[parent_id].append(child)

    # 2. Concurrent I/O: Fetch all required parents at once
    parent_docs_map = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        future_to_id = {
            executor.submit(_safe_load_parent_doc, pid): pid 
            for pid in parent_to_children.keys()
        }
        for future in concurrent.futures.as_completed(future_to_id):
            pid = future_to_id[future]
            doc = future.result()
            if doc:
                doc.metadata["best_child_score"] = child_scores.get(pid, 0)
                parent_docs_map[pid] = doc

    # Sort parents by their best child score
    sorted_parents = sorted(
        parent_docs_map.values(),
        key=lambda d: d.metadata.get("best_child_score", 0),
        reverse=True
    )

    # 3. Assemble final context strictly enforcing token limits
    total_tokens = 0
    final_documents = []
    dropped = 0

    for doc in sorted_parents:
        parent_id = doc.metadata.get("parent_id")
        doc_tokens = _count_tokens(doc.page_content)
        
        # If the parent fits entirely, add it.
        if total_tokens + doc_tokens <= MAX_CONTEXT_TOKENS:
            final_documents.append(doc)
            total_tokens += doc_tokens
        else:
            # STRATEGY CHANGE: Instead of blindly truncating the parent (which might 
            # delete the relevant context), we fallback to injecting just the 
            # highly-ranked child chunks for this parent.
            logger.info(f"Parent {parent_id} too large. Falling back to child chunks.")
            
            for child in parent_to_children.get(parent_id, []):
                child_tokens = _count_tokens(child.page_content)
                if total_tokens + child_tokens <= MAX_CONTEXT_TOKENS:
                    final_documents.append(child)
                    total_tokens += child_tokens
                else:
                    dropped += 1

    if dropped > 0:
        logger.info("Token budget reached (%d/%d). Dropped %d lower-priority item(s).",
                    total_tokens, MAX_CONTEXT_TOKENS, dropped)

    logger.info("Context assembled: %d document(s), ~%d tokens",
                len(final_documents), total_tokens)
                
    return {"parent_documents": final_documents}