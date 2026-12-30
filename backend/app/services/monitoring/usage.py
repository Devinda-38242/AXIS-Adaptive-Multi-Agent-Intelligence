"""Provider-reported usage metadata extraction for Gemini responses."""

from pydantic import BaseModel, ConfigDict, Field


class TokenUsage(BaseModel):
    """Token counts only when the Gemini response provides them."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cached_content_tokens: int | None = Field(default=None, ge=0)
    thoughts_tokens: int | None = Field(default=None, ge=0)
    tool_use_prompt_tokens: int | None = Field(default=None, ge=0)


def _read(metadata: object, key: str) -> object:
    if isinstance(metadata, dict):
        return metadata.get(key)
    return getattr(metadata, key, None)


def _token_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def extract_token_usage(response: object) -> TokenUsage:
    """Map available Gemini ``usage_metadata`` values without estimating."""

    metadata = getattr(response, "usage_metadata", None)
    if metadata is None:
        return TokenUsage()

    return TokenUsage(
        input_tokens=_token_count(_read(metadata, "prompt_token_count")),
        output_tokens=_token_count(_read(metadata, "candidates_token_count")),
        total_tokens=_token_count(_read(metadata, "total_token_count")),
        cached_content_tokens=_token_count(
            _read(metadata, "cached_content_token_count")
        ),
        thoughts_tokens=_token_count(_read(metadata, "thoughts_token_count")),
        tool_use_prompt_tokens=_token_count(
            _read(metadata, "tool_use_prompt_token_count")
        ),
    )
