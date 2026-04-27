"""
Simplified and abstracted API integrations.
This file serves as a facade for the SiliconFlow, Hugging Face, and Anthropic providers.
Implementation details are located in the `api/providers/` directory.
"""
import os
import logging
from typing import List, Dict, Any, Optional

import ollama
from dotenv import load_dotenv
from tracing import get_langfuse, observe

from api.providers import (
    SiliconFlowProvider,
    HuggingFaceProvider,
    AnthropicProvider,
)

load_dotenv()

logger = logging.getLogger(__name__)

# ── Configuration ────────────────────────────────────────────────────────
_SILICON_API_KEY = os.getenv("SILICON_API_KEY")
_SILICON_BASE_URL = os.getenv("SILICON_BASE_URL", "https://api.siliconflow.com/v1")
_HF_TOKEN = os.getenv("HF_TOKEN")
_HF_LLM_MODEL = os.getenv("HF_LLM_MODEL", "Qwen/Qwen3.5-27B")
_HF_RERANKER_MODEL = os.getenv("HF_RERANKER_MODEL", "Qwen/Qwen3-Reranker-0.6B")

_ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
_ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")

_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")

_USER_ERROR_MSG = "エラーが発生しました。しばらくしてからもう一度お試しください。"

# ── Provider Initialisation ──────────────────────────────────────────────

# Models are often derived from HF names if not explicitly set for Silicon
_SILICON_LLM_MODEL = os.getenv("SILICON_LLM_MODEL") or _HF_LLM_MODEL.split(":")[0]
_SILICON_RERANKER_MODEL = os.getenv("SILICON_RERANKER_MODEL") or _HF_RERANKER_MODEL.split(":")[0]

if _SILICON_API_KEY:
    _llm_provider = SiliconFlowProvider(
        api_key=_SILICON_API_KEY,
        model=_SILICON_LLM_MODEL,
        reranker_model="Qwen/Qwen3-Reranker-0.6B",
        base_url=_SILICON_BASE_URL
    )
    _reranker_provider = _llm_provider # It implements both
    logger.info("Using SiliconFlow — LLM: %s | Reranker: %s", _SILICON_LLM_MODEL, _SILICON_RERANKER_MODEL)
elif _HF_TOKEN:
    _llm_provider = HuggingFaceProvider(
        api_key=_HF_TOKEN,
        model=_HF_LLM_MODEL,
        reranker_model=_HF_RERANKER_MODEL
    )
    _reranker_provider = _llm_provider
    logger.info("Using Hugging Face — LLM: %s | Reranker: %s", _HF_LLM_MODEL, _HF_RERANKER_MODEL)
else:
    logger.warning("No inference API key set (SILICON_API_KEY or HF_TOKEN).")
    _llm_provider = None
    _reranker_provider = None

# Anthropic is kept separate as it is often used for specific heavy-lifting tasks
_claude_provider = AnthropicProvider(api_key=_ANTHROPIC_API_KEY, model=_ANTHROPIC_MODEL) if _ANTHROPIC_API_KEY else None

# ── Public API ───────────────────────────────────────────────────────────

@observe(name="chat-completion", as_type="generation")
def chat_completion(
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    response_format: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not _llm_provider:
        return {"message": {"content": _USER_ERROR_MSG}}
    
    lf = get_langfuse()
    if lf:
        lf.update_current_generation(
            model=getattr(_llm_provider, "model", "unknown"),
            input=messages
        )
        
    try:
        response = _llm_provider.chat_completion(messages, temperature, response_format)
        if lf:
            lf.update_current_generation(output=response["message"]["content"])
        return response
    except Exception as exc:
        logger.error(f"Chat completion failed: {exc}")
        if lf:
            lf.update_current_generation(level="ERROR", status_message=str(exc))
        return {"message": {"content": _USER_ERROR_MSG}}


async def chat_completion_astream(
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
):
    if not _llm_provider:
        yield _USER_ERROR_MSG
        return

    try:
        async for token in _llm_provider.chat_completion_astream(messages, temperature):
            yield token
    except Exception as exc:
        logger.error(f"Streaming chat completion failed: {exc}")
        yield _USER_ERROR_MSG


@observe(name="rerank", as_type="span")
def rerank_documents(query: str, documents: List[str]) -> List[float]:
    if not _reranker_provider or not documents:
        return [0.0] * len(documents)

    lf = get_langfuse()
    if lf:
        lf.update_current_span(input={"query": query, "num_docs": len(documents)})

    try:
        scores = _reranker_provider.rerank(query, documents)
        if lf:
            lf.update_current_span(output={"num_scores": len(scores)})
        return scores
    except Exception as exc:
        logger.error(f"Reranking failed: {exc}")
        if lf:
            lf.update_current_span(level="ERROR", status_message=str(exc))
        return [0.0] * len(documents)


@observe(name="claude-completion", as_type="generation")
def claude_chat_completion(messages: List[Dict[str, str]], temperature: float = 0.0) -> Dict[str, Any]:
    if not _claude_provider:
        return {"message": {"content": _USER_ERROR_MSG}}
    
    try:
        return _claude_provider.chat_completion(messages, temperature)
    except Exception as exc:
        logger.error(f"Claude chat completion failed: {exc}")
        return {"message": {"content": _USER_ERROR_MSG}}


async def claude_chat_completion_astream(messages: List[Dict[str, str]], temperature: float = 0.0):
    if not _claude_provider:
        yield _USER_ERROR_MSG
        return

    try:
        async for token in _claude_provider.chat_completion_astream(messages, temperature):
            yield token
    except Exception as exc:
        logger.error(f"Claude streaming failed: {exc}")
        yield _USER_ERROR_MSG


@observe(name="embed", as_type="span")
def embed_query(text: str) -> list | None:
    """Get embedding for a single text using the configured provider (Ollama)."""
    lf = get_langfuse()
    if lf:
        lf.update_current_span(input={"text_length": len(text), "model": _EMBEDDING_MODEL})
    try:
        response = ollama.embed(model=_EMBEDDING_MODEL, input=text)
        emb = response.get("embeddings", [response.get("embedding")])[0]
        return emb if emb else None
    except Exception as exc:
        logger.error(f"Embedding failed: {exc}")
        if lf:
            lf.update_current_span(level="ERROR", status_message=str(exc))
        return None
