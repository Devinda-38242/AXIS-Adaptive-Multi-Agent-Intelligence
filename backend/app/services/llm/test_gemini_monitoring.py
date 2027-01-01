"""Offline tests for Gemini usage metadata extraction and instrumentation."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from google.genai import errors
from pydantic import BaseModel

from app.services.llm import gemini_service as gemini_module
from app.services.llm.gemini_service import GeminiService
from app.services.monitoring.context import (
    MonitoringContext,
    reset_monitoring_context,
    set_monitoring_context,
)
from app.services.monitoring.usage import extract_token_usage


def _response(
    text: str = "response",
    *,
    usage: SimpleNamespace | None = None,
    embeddings: list | None = None,
):
    return SimpleNamespace(
        text=text,
        usage_metadata=usage,
        embeddings=embeddings,
    )


@pytest.fixture
def gemini_service(monkeypatch):
    service = GeminiService.__new__(GeminiService)
    service.model = "gemini-test"
    service.client = MagicMock()
    service.client.aio.models.generate_content = AsyncMock()
    service.client.aio.models.embed_content = AsyncMock()
    events: list[dict] = []

    async def record(values):
        events.append(values)

    monkeypatch.setattr(gemini_module, "persist_llm_usage_event", record)
    return service, events


def test_extract_usage_metadata_maps_provider_fields_without_estimating():
    usage = extract_token_usage(
        _response(
            usage=SimpleNamespace(
                prompt_token_count=12,
                candidates_token_count=7,
                total_token_count=19,
                cached_content_token_count=3,
                thoughts_token_count=2,
                tool_use_prompt_token_count=4,
            )
        )
    )

    assert usage.input_tokens == 12
    assert usage.output_tokens == 7
    assert usage.total_tokens == 19
    assert usage.cached_content_tokens == 3
    assert usage.thoughts_tokens == 2
    assert usage.tool_use_prompt_tokens == 4


def test_missing_or_invalid_provider_usage_is_none():
    missing = extract_token_usage(_response())
    invalid = extract_token_usage(
        _response(
            usage=SimpleNamespace(
                prompt_token_count=True,
                candidates_token_count=-1,
                total_token_count="unknown",
            )
        )
    )

    assert missing.input_tokens is None
    assert missing.total_tokens is None
    assert invalid.input_tokens is None
    assert invalid.output_tokens is None
    assert invalid.total_tokens is None


@pytest.mark.asyncio
async def test_text_generation_preserves_return_and_records_safe_success(
    gemini_service,
):
    service, events = gemini_service
    service.client.aio.models.generate_content.return_value = _response(
        "private answer",
        usage=SimpleNamespace(
            prompt_token_count=11,
            candidates_token_count=5,
            total_token_count=16,
        ),
    )

    result = await service.generate_text("private prompt")

    assert result == "private answer"
    assert service.client.aio.models.generate_content.await_args.kwargs["model"] == service.model
    assert len(events) == 1
    event = events[0]
    assert event["operation_type"] == "generate_text"
    assert event["model_name"] == "gemini-test"
    assert event["attempt_count"] == 1
    assert event["success"] is True
    assert event["error_type"] is None
    assert event["input_tokens"] == 11
    assert event["output_tokens"] == 5
    assert event["total_tokens"] == 16
    assert "private prompt" not in repr(event)
    assert "private answer" not in repr(event)
    assert "contents" not in event


class _StructuredResponse(BaseModel):
    value: str


@pytest.mark.asyncio
async def test_structured_generation_records_override_model_and_operation(
    gemini_service,
):
    service, events = gemini_service
    service.client.aio.models.generate_content.return_value = _response(
        '{"value":"ok"}'
    )

    result = await service.generate_structured_json(
        "prompt",
        _StructuredResponse,
        model="gemini-custom",
    )

    assert result == '{"value":"ok"}'
    assert service.client.aio.models.generate_content.await_args.kwargs["model"] == "gemini-custom"
    assert events[0]["operation_type"] == "generate_structured_json"
    assert events[0]["model_name"] == "gemini-custom"
    assert events[0]["input_tokens"] is None


@pytest.mark.asyncio
async def test_structured_generation_uses_configured_model_without_override(gemini_service):
    service, _events = gemini_service
    service.client.aio.models.generate_content.return_value = _response('{"value":"ok"}')

    await service.generate_structured_json("prompt", _StructuredResponse)

    assert service.client.aio.models.generate_content.await_args.kwargs["model"] == service.model


@pytest.mark.asyncio
async def test_embedding_records_usage_and_preserves_vector_return(gemini_service):
    service, events = gemini_service
    service.client.aio.models.embed_content.return_value = _response(
        usage=SimpleNamespace(prompt_token_count=8, total_token_count=8),
        embeddings=[SimpleNamespace(values=[0.1, 0.2])],
    )

    vectors = await service.embed_texts(["private document"])

    assert vectors == [[0.1, 0.2]]
    assert events[0]["operation_type"] == "embed_texts"
    assert events[0]["attempt_count"] == 1
    assert events[0]["input_tokens"] == 8
    assert events[0]["output_tokens"] is None
    assert "private document" not in repr(events[0])


@pytest.mark.asyncio
async def test_transient_api_error_retries_count_as_one_logical_request(
    gemini_service,
    monkeypatch,
):
    service, events = gemini_service
    service.client.aio.models.generate_content.side_effect = [
        errors.APIError(503, {"error": {"message": "temporary"}}),
        _response("done"),
    ]
    monkeypatch.setattr(gemini_module.asyncio, "sleep", AsyncMock())

    assert await service.generate_text("prompt") == "done"

    assert service.client.aio.models.generate_content.await_count == 2
    assert len(events) == 1
    assert events[0]["attempt_count"] == 2
    assert events[0]["success"] is True
    assert events[0]["error_type"] is None


@pytest.mark.asyncio
async def test_failure_after_retries_records_one_failed_logical_request(
    gemini_service,
    monkeypatch,
):
    service, events = gemini_service
    service.client.aio.models.generate_content.side_effect = [
        errors.APIError(503, {"error": {"message": "private provider detail"}})
        for _ in range(3)
    ]
    monkeypatch.setattr(gemini_module.asyncio, "sleep", AsyncMock())

    with pytest.raises(RuntimeError, match="temporarily overloaded"):
        await service.generate_text("private prompt")

    assert len(events) == 1
    assert events[0]["attempt_count"] == 3
    assert events[0]["success"] is False
    assert events[0]["error_type"] == "APIError"
    assert "private provider detail" not in repr(events[0])
    assert "private prompt" not in repr(events[0])


@pytest.mark.asyncio
async def test_invalid_provider_request_logs_sanitized_diagnostics_without_retry(
    gemini_service,
    caplog,
):
    service, events = gemini_service
    prompt = "private conversation content"
    service.client.aio.models.generate_content.side_effect = errors.APIError(
        400,
        {
            "error": {
                "code": 400,
                "status": "INVALID_ARGUMENT",
                "message": f"Invalid request near {prompt} AIza123456789012345678901234567890",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "reason": "INVALID_RESPONSE_SCHEMA",
                        "domain": "generativelanguage.googleapis.com",
                    }
                ],
            }
        },
    )

    with pytest.raises(RuntimeError) as raised:
        await service.generate_structured_json(prompt, _StructuredResponse)

    assert "private conversation content" not in str(raised.value)
    assert service.client.aio.models.generate_content.await_count == 1
    assert len(events) == 1
    assert events[0]["success"] is False
    assert "http_status=400" in caplog.text
    assert "provider_status=INVALID_ARGUMENT" in caplog.text
    assert "provider_error_code=400" in caplog.text
    assert "reason': 'INVALID_RESPONSE_SCHEMA'" in caplog.text
    assert "private conversation content" not in caplog.text
    assert "AIza123456789012345678901234567890" not in caplog.text
    assert "[request content redacted]" in caplog.text


@pytest.mark.asyncio
async def test_concurrent_requests_keep_workflow_context_separate(
    gemini_service,
):
    service, events = gemini_service

    async def generate(*, contents, **_kwargs):
        await asyncio.sleep(0)
        return _response(
            contents,
            usage=SimpleNamespace(
                prompt_token_count=1 if contents == "first" else 2
            ),
        )

    service.client.aio.models.generate_content.side_effect = generate

    async def invoke(workflow_id: str, prompt: str):
        token = set_monitoring_context(
            MonitoringContext(workflow_id=workflow_id, thread_id=f"t-{workflow_id}")
        )
        try:
            return await service.generate_text(prompt)
        finally:
            reset_monitoring_context(token)

    await asyncio.gather(invoke("workflow-1", "first"), invoke("workflow-2", "second"))

    assert {
        event["workflow_id"]: (event["thread_id"], event["input_tokens"])
        for event in events
    } == {
        "workflow-1": ("t-workflow-1", 1),
        "workflow-2": ("t-workflow-2", 2),
    }


@pytest.mark.asyncio
async def test_instrumentation_failure_does_not_change_successful_request(
    gemini_service,
    monkeypatch,
):
    service, _events = gemini_service
    service.client.aio.models.generate_content.return_value = _response("ok")

    async def fail_to_record(_values):
        raise RuntimeError("storage unavailable")

    monkeypatch.setattr(gemini_module, "persist_llm_usage_event", fail_to_record)
    assert await service.generate_text("prompt") == "ok"
