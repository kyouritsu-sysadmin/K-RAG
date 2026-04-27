import json
import os
import shutil
import chromadb
from tqdm import tqdm
from dotenv import load_dotenv
from pathlib import Path
import sys

# Ensure endpoints is importable
_pkg_root = str(Path(__file__).resolve().parents[1])
if _pkg_root not in sys.path:
    sys.path.insert(0, _pkg_root)

from endpoints import embed_query
from langchain_core.documents import Document
from langchain.storage import LocalFileStore
from langchain.storage._lc_store import create_kv_docstore

load_dotenv()

# 1. Define Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHILD_JSON = str(PROJECT_ROOT / "ingest" / "child_chunks.json")
PARENT_JSON = str(PROJECT_ROOT / "ingest" / "parent_chunks.json")
CHROMA_PERSIST_DIR = str(PROJECT_ROOT / os.getenv("CHROMA_PERSIST_DIR", "database/chroma_db"))
PARENT_STORE_DIR = str(PROJECT_ROOT / "database" / "parent_store")

def clean_old_stores():
    """Remove old ChromaDB and parent store to ensure a clean rebuild."""
    for path in [CHROMA_PERSIST_DIR, PARENT_STORE_DIR]:
        if os.path.exists(path):
            shutil.rmtree(path)
            print(f"🗑️  Cleaned old store: {path}")
    print()

def load_json_to_docs(filepath):
    """Loads JSON and converts to LangChain Document objects."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return [Document(page_content=item["page_content"], metadata=item["metadata"]) for item in data]

def get_embedding(text):
    """Get embedding for a single text using the abstracted endpoints module."""
    return embed_query(text)

def build_vector_database():
    clean_old_stores()
    print("Loading documents from JSON...")
    child_docs = load_json_to_docs(CHILD_JSON)
    parent_docs = load_json_to_docs(PARENT_JSON)

    # 2. Initialize ChromaDB directly (no LangChain wrapper)
    chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    collection = chroma_client.get_or_create_collection(
        name="manufacturing_chunks",
        metadata={"hnsw:space": "cosine"}
    )

    print(f"Preparing to embed {len(child_docs)} child chunks...")

    # 3. Map parent_id to doc_id for the MultiVectorRetriever
    for doc in child_docs:
        if "parent_id" in doc.metadata:
            doc.metadata["doc_id"] = doc.metadata["parent_id"]

    # 4. Embed and insert ONE document at a time to gracefully handle token limit errors
    skipped = 0
    success = 0
    for i, doc in enumerate(tqdm(child_docs, desc="Embedding Chunks")):
        try:
            embedding = get_embedding(doc.page_content)
            
            # ChromaDB requires string values in metadata
            safe_metadata = {}
            for k, v in doc.metadata.items():
                if isinstance(v, bool):
                    safe_metadata[k] = str(v)
                elif v is None:
                    safe_metadata[k] = ""
                else:
                    safe_metadata[k] = v
            
            collection.add(
                ids=[f"child_{i}"],
                embeddings=[embedding],
                documents=[doc.page_content],
                metadatas=[safe_metadata]
            )
            success += 1
        except Exception as e:
            skipped += 1
            if skipped <= 3:
                print(f"\n⚠️ Skipped chunk {i} (len={len(doc.page_content)} chars): {str(e)[:100]}")

    print(f"\n✅ Successfully embedded {success} chunks. Skipped {skipped} chunks.")

    # 5. Store Parent Documents in the KV Document Store
    fs = LocalFileStore(PARENT_STORE_DIR)
    store = create_kv_docstore(fs)
    
    parent_kv_pairs = []
    for doc in parent_docs:
        parent_id = doc.metadata.get("doc_id")
        if parent_id:
            parent_kv_pairs.append((parent_id, doc))

    store.mset(parent_kv_pairs)
    print(f"Successfully stored {len(parent_kv_pairs)} parent documents.")
    print("Database build complete!")

if __name__ == "__main__":
    build_vector_database()