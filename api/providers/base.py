from abc import ABC, abstractmethod
from typing import List, Dict, Any, AsyncGenerator, Optional

class LLMProvider(ABC):
    @abstractmethod
    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Synchronous chat completion."""
        pass

    @abstractmethod
    async def chat_completion_astream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        """Asynchronous streaming chat completion."""
        pass

class RerankerProvider(ABC):
    @abstractmethod
    def rerank(self, query: str, documents: List[str]) -> List[float]:
        """Rerank a list of documents based on a query."""
        pass
