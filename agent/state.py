"""
LangGraph state definition for the Agentic RAG pipeline.
"""
from typing import TypedDict, List, Optional
from langchain_core.documents import Document


class AgentState(TypedDict):
    raw_query: str
    model_name: Optional[str]
    conversation_history: List[dict]   # [{"role": "user"|"assistant", "content": str}, ...]
    refined_queries: List[str]
    metadata_filters: Optional[dict]
    retrieved_children: List[Document]
    reranked_children: List[Document]
    context_documents: List[Document]
    final_answer: str
    citations: List[dict]
    error_message: Optional[str]
