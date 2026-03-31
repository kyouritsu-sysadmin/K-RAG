from pydantic import BaseModel, Field
from typing import List 

class ChatRequest(BaseModel):   
    raw_query : str = Field(max_length=1000, description="user query")
    model_name : str | None = Field(default=None, description="selected model")

class Citation(BaseModel):
    doc_id  : str
    file_name : str
    folder: str

class ChatResponse(BaseModel):
    answers: str
    citations : List[Citation]
