import json
import logging
import requests
import asyncio
from typing import List, Dict, Any, AsyncGenerator, Optional

from .base import LLMProvider, RerankerProvider

logger = logging.getLogger(__name__)

class HuggingFaceProvider(LLMProvider, RerankerProvider):
    def __init__(self, api_key: str, model: str, reranker_model: str):
        self.api_key = api_key
        self.model = model
        self.reranker_model = reranker_model
        self.timeout = (120, 120)

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Wait-For-Model": "true",
        }

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        url = "https://router.huggingface.co/v1/chat/completions"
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
            content = data["choices"][0]["message"]["content"].strip()
            return {"message": {"content": content}}
        except Exception as exc:
            logger.error(f"Hugging Face chat error: {exc}")
            raise

    async def chat_completion_astream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        # HF Serverless does not natively support SSE streaming reliably across all models
        # Falling back to synchronous call in a thread
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(None, self.chat_completion, messages, temperature)
        yield response["message"]["content"]

    def rerank(self, query: str, documents: List[str]) -> List[float]:
        url = f"https://router.huggingface.co/hf-inference/models/{self.reranker_model}"
        payload = {
            "inputs": [{"text": query, "text_pair": doc} for doc in documents]
        }
        try:
            response = requests.post(url, headers=self._headers(), json=payload, timeout=self.timeout)
            response.raise_for_status()
            raw = response.json()
            return self._parse_hf_rerank(raw, len(documents))
        except Exception as exc:
            logger.error(f"Hugging Face rerank error: {exc}")
            raise

    def _parse_hf_rerank(self, raw: Any, num_docs: int) -> List[float]:
        """Complex parsing logic for HF inference outputs."""
        scores = [0.0] * num_docs
        items = raw if isinstance(raw, list) else []
        
        # Unwrap single-wrapper: [[d0, d1, ...]] -> [d0, d1, ...]
        if len(items) == 1 and isinstance(items[0], list):
            items = items[0]

        if items and all(isinstance(x, (int, float)) for x in items):
            for i, x in enumerate(items):
                if i < num_docs:
                    scores[i] = float(x)
        else:
            for i, item in enumerate(items):
                if i >= num_docs:
                    break
                if isinstance(item, list):
                    scores[i] = self._label_list_to_score(item)
                elif isinstance(item, dict):
                    if "index" in item:
                        idx = int(item["index"])
                        if 0 <= idx < num_docs:
                            scores[idx] = float(item.get("score", 0.0))
                    else:
                        scores[i] = self._label_dict_to_score(item)
        return scores

    def _label_dict_to_score(self, item: dict) -> float:
        label = item.get("label", "")
        score = float(item.get("score", 0.0))
        if label in ("LABEL_0", "not_relevant", "contradiction"):
            return 1.0 - score
        return score

    def _label_list_to_score(self, label_list: list) -> float:
        label1_score = label0_score = no_label_score = None
        for entry in label_list:
            if not isinstance(entry, dict): continue
            label = entry.get("label", "")
            s = float(entry.get("score", 0.0))
            if label in ("LABEL_1", "relevant"): label1_score = s
            elif label in ("LABEL_0", "not_relevant"): label0_score = s
            elif not label and no_label_score is None: no_label_score = s
        if label1_score is not None: return label1_score
        if label0_score is not None: return 1.0 - label0_score
        return no_label_score or 0.0
