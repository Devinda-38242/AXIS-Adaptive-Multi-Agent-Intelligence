
from dataclasses import field
from multiprocessing import Value
from xml.parsers.expat import model

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length = 1,
        max_length = 10000,
        description = "The message or prompt sent to AXIS",
    )
    
    @field_validator("message")
    @classmethod
    def validate_message(cls, value:str) -> str:
        value = value.strip()
        
        if not value:
            raise ValueError("Message cannot be empty")
        
        return value
    
    
class ChatResponse(BaseModel):
    response: str
    model: str
    status: str 