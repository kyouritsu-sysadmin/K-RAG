import json
import logging
import requests
import httpx
from typing import List, Dict, Any, AsyncGenerator, Optional
from httpx_sse import aconnect_sse

from .base import LLMProvider, RerankerProvider

logger = logging.getLogger(__name__)

class SiliconFlowProvider(LLMProvider, RerankerProvider):
    def __init__(self, api_key: str, model: str, reranker_model: str, base_url: str = "https://api.siliconflow.com/v1"):
        self.api_key = api_key
        self.model = model
        self.reranker_model = reranker_model
        self.base_url = base_url
        self.timeout = (120, 120)

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 2048,
        }
        if response_format:
            payload["response_format"] = response_format

        try:
            response = requests.post(url, headers=self._headers(), json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            
            content = ""
            if data.get("choices") and len(data["choices"]) > 0:
                msg = data["choices"][0].get("message", {})
                content = (msg.get("content") or msg.get("reasoning_content") or "").strip()
                if "<think>" in content and "</think>" in content:
                    content = content.split("</think>")[-1].strip()
            return {"message": {"content": content}}
        except Exception as exc:
            logger.error(f"SiliconFlow chat error: {exc}")
            raise

    async def chat_completion_astream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 2048,
            "stream": True,
        }
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with aconnect_sse(client, "POST", url, json=payload, headers=self._headers()) as event_source:
                    async for event in event_source.aiter_sse():
                        if event.data == "[DONE]":
                            return
                        chunk = json.loads(event.data)
                        choices = chunk.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                yield content
        except Exception as exc:
            logger.error(f"SiliconFlow streaming error: {exc}")
            raise

    def rerank(self, query: str, documents: List[str]) -> List[float]:
        url = f"{self.base_url}/rerank"
        # SiliconFlow rerank spec: only model, query, documents are required.
        # top_n and return_documents are optional; some model/API versions reject unknown fields.
        payload = {
            "model": self.reranker_model,
            "query": query,
            "documents": documents,
        }
        response = None
        try:
            response = requests.post(url, headers=self._headers(), json=payload, timeout=self.timeout)
            # Log the full response body before raising to aid debugging
            if not response.ok:
                logger.error(
                    "SiliconFlow rerank HTTP %s — body: %.800s",
                    response.status_code, response.text,
                )
            response.raise_for_status()
            data = response.json()

            scores = [0.0] * len(documents)
            for r in data.get("results", []):
                idx = int(r["index"])
                if 0 <= idx < len(scores):
                    scores[idx] = float(r["relevance_score"])
            logger.debug(
                "SiliconFlow rerank OK — model: %s, docs: %d, scores: %s",
                self.reranker_model, len(documents), scores[:5],
            )
            return scores
        except requests.exceptions.HTTPError as exc:
            logger.error(
                "SiliconFlow rerank HTTPError %s — url: %s — body: %.800s",
                exc.response.status_code if exc.response is not None else "?",
                url,
                getattr(response, "text", ""),
            )
            raise
        except Exception as exc:
            logger.error("SiliconFlow rerank error: %s — %s", type(exc).__name__, exc)
            raise
