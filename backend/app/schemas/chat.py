
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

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

    dataset_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=36,
        description="ID of an existing dataset owned by the authenticated user",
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
    def validate_identifiers(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()

            if not value:
                raise ValueError("Identifier cannot be empty")

        return value

    @field_validator("dataset_id")
    @classmethod
    def validate_dataset_id(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Dataset ID cannot be empty")
        return value


class ChatResponse(BaseModel):
    response: str
    model: str
    status: str
    session_id: str
    user_id: str
    workflow_id: str | None = None
    thread_id: str | None = None
    workflow_status: str | None = None
