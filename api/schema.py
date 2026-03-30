from pydantic import BaseModel, Field
from typing import List 

class ChatRequest(BaseModel):   
    raw_query : str = Field(max_length=300, description="user query")

class Citation(BaseModel):
    doc_id  : str
    file_name : str
    folder: str

class ChatResponse(BaseModel):
    final_answer: str
    citations : List[Citation]

