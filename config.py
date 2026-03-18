"""
Central configuration for the Agentic RAG pipeline.
"""
import os
from pathlib import Path

# Paths (relative to the rag/ project root)
PROJECT_ROOT = Path(__file__).parent.resolve()
CHROMA_PERSIST_DIR = str(PROJECT_ROOT / "database" / "chroma_db")
PARENT_STORE_DIR = str(PROJECT_ROOT / "database" / "parent_store")
CHROMA_COLLECTION = "manufacturing_chunks"

# Models
EMBEDDING_MODEL = "bge-m3"
LLM_MODEL = "qwen2.5:7b"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

# Retrieval tuning
VECTOR_SEARCH_K = 20
RERANKER_TOP_K = 5
RERANKER_THRESHOLD = 0.5
MAX_CONTEXT_TOKENS = 6000

# Ollama connection
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
