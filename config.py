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

# Hugging Face Endpoints Models
HF_LLM_MODEL = "Qwen/Qwen3.5-9B:together" # Qwen reasoning model (9B)
HF_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

# Retrieval tuning
VECTOR_SEARCH_K = 20
RERANKER_TOP_K = 20
RERANKER_THRESHOLD = 0.0
MAX_CONTEXT_TOKENS = 24000

# Ollama connection
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
