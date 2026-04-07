import logging
import anthropic
from typing import List, Dict, Any, AsyncGenerator, Optional

from .base import LLMProvider

logger = logging.getLogger(__name__)

class AnthropicProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "claude-haiku-4-5-20251001"):
        self.api_key = api_key
        self.model = model
        self.timeout = 30.0

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        client = anthropic.Anthropic(api_key=self.api_key, timeout=self.timeout)
        system_prompt = next((m["content"] for m in messages if m["role"] == "system"), "")
        user_messages = [m for m in messages if m["role"] != "system"]

        try:
            response = client.messages.create(
                model=self.model,
                max_tokens=2048,
                temperature=temperature,
                system=system_prompt,
                messages=user_messages,
            )
            return {"message": {"content": response.content[0].text}}
        except Exception as exc:
            logger.error(f"Anthropic chat error: {exc}")
            raise

    async def chat_completion_astream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
    ) -> AsyncGenerator[str, None]:
        client = anthropic.AsyncAnthropic(api_key=self.api_key, timeout=self.timeout)
        system_prompt = next((m["content"] for m in messages if m["role"] == "system"), "")
        user_messages = [m for m in messages if m["role"] != "system"]

        try:
            async with client.messages.stream(
                model=self.model,
                max_tokens=2048,
                temperature=temperature,
                system=system_prompt,
                messages=user_messages,
            ) as stream:
                async for text in stream.text_stream:
                    yield text
        except Exception as exc:
            logger.error(f"Anthropic streaming error: {exc}")
            raise
