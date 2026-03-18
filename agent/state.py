"""
LangGraph state definition for the Agentic RAG pipeline.
"""
from typing import TypedDict, List, Optional
from langchain_core.documents import Document


class AgentState(TypedDict):
    raw_query: str
    refined_query: str
    metadata_filters: Optional[dict]
    retrieved_children: List[Document]
    reranked_children: List[Document]
    parent_documents: List[Document]
    final_answer: str
    citations: List[str]
