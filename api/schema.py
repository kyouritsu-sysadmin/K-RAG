from pydantic import BaseModel, Field
from typing import List, Literal


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    raw_query: str = Field(max_length=1000, description="user query")
    model_name: str | None = Field(default=None, description="selected model")
    conversation_history: List[HistoryMessage] = Field(
        default_factory=list,
        description="recent prior turns (oldest first, max 6 recommended)",
    )

class Citation(BaseModel):
    doc_id  : str
    file_name : str
    folder: str

class ChatResponse(BaseModel):
    answers: str
    citations : List[Citation]
