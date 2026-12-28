
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The message or prompt sent to AXIS",
    )

    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description="Unique identifier for the conversation session",
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Message cannot be empty")

        return value

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()

            if not value:
                raise ValueError("Session ID cannot be empty")

        return value


class ChatResponse(BaseModel):
    response: str
    model: str
    status: str
    session_id: str