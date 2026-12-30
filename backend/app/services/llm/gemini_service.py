import asyncio
import random
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from app.core.config import settings
from app.core.logging import get_logger
from app.services.monitoring.context import get_monitoring_context
from app.services.monitoring.persistence import persist_llm_usage_event
from app.services.monitoring.usage import TokenUsage, extract_token_usage

logger = get_logger(__name__)


class _RequestMonitor:
    """Tracks attempts and response metadata without retaining API content."""

    def __init__(self) -> None:
        self.request_id = str(uuid4())
        self.attempt_count = 0
        self.error_type: str | None = None
        self.usage = TokenUsage()

    async def call(
        self,
        operation: Callable[..., Any],
        **kwargs: Any,
    ) -> Any:
        self.attempt_count += 1
        response = await operation(**kwargs)
        try:
            usage = extract_token_usage(response)
            if any(value is not None for value in usage.model_dump().values()):
                self.usage = usage
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Gemini usage metadata extraction failed | request_id=%s category=%s",
                self.request_id,
                type(exc).__name__,
            )
        return response

    def note_error(self, error: BaseException) -> None:
        self.error_type = type(error).__name__


class GeminiService:
    """Handles communication with the Gemini API."""

    def __init__(self):
        if not settings.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing.")

        self.model = settings.GEMINI_MODEL
        self.client = genai.Client(
            api_key=settings.GEMINI_API_KEY
        )

    @asynccontextmanager
    async def _monitor_request(
        self,
        operation_type: str,
        model_name: str,
    ) -> AsyncIterator[_RequestMonitor]:
        monitor = _RequestMonitor()
        event_id = str(uuid4())
        started_at = datetime.now(UTC)
        start_time = time.perf_counter()
        success = False
        try:
            yield monitor
            success = True
        except Exception as exc:
            if monitor.error_type is None:
                monitor.note_error(exc)
            raise
        finally:
            completed_at = datetime.now(UTC)
            completed_at = max(completed_at, started_at)
            duration_ms = max(
                0.0,
                (time.perf_counter() - start_time) * 1000,
            )
            context = get_monitoring_context()
            usage = monitor.usage.model_dump()
            try:
                await persist_llm_usage_event(
                    {
                        "event_id": event_id,
                        "request_id": monitor.request_id,
                        "model_name": model_name,
                        "operation_type": operation_type,
                        "started_at": started_at,
                        "completed_at": completed_at,
                        "duration_ms": duration_ms,
                        "attempt_count": max(1, monitor.attempt_count),
                        "success": success,
                        "error_type": None if success else monitor.error_type,
                        **usage,
                        "workflow_id": context.workflow_id if context else None,
                        "thread_id": context.thread_id if context else None,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "LLM usage instrumentation failed | event_id=%s category=%s",
                    event_id,
                    type(exc).__name__,
                )

    async def generate_text(self, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        max_attempts = 3

        async with self._monitor_request(
            "generate_text",
            self.model,
        ) as monitor:
            for attempt in range(max_attempts):
                try:
                    response = await monitor.call(
                        self.client.aio.models.generate_content,
                        model=self.model,
                        contents=prompt,
                    )

                    if not response.text:
                        raise RuntimeError(
                            "Gemini returned an empty response."
                        )

                    return response.text

                except errors.APIError as exc:
                    monitor.note_error(exc)
                    if exc.code == 503 and attempt < max_attempts - 1:
                        delay = (2 ** attempt) + random.uniform(0, 0.5)
                        await asyncio.sleep(delay)
                        continue

                    if exc.code == 503:
                        raise RuntimeError(
                            "Gemini is temporarily overloaded. "
                            "Please try again shortly."
                        ) from exc

                    if exc.code == 429:
                        raise RuntimeError(
                            "Gemini API rate limit reached. "
                            "Please try again later."
                        ) from exc

                    raise RuntimeError(
                        f"Gemini API request failed (HTTP {exc.code})."
                    ) from exc

            raise RuntimeError(
                "Gemini request failed after multiple attempts."
            )

    async def generate_structured_json(
        self,
        prompt: str,
        response_schema: type[BaseModel],
        model: str | None = None,
    ) -> str:
        """Request schema-constrained JSON output from Gemini."""

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        target_model = model.strip() if model and model.strip() else self.model
        max_attempts = 3

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=0.1,
        )

        async with self._monitor_request(
            "generate_structured_json",
            target_model,
        ) as monitor:
            for attempt in range(max_attempts):
                try:
                    response = await monitor.call(
                        self.client.aio.models.generate_content,
                        model=target_model,
                        contents=prompt,
                        config=config,
                    )

                    if not response.text:
                        raise RuntimeError(
                            "Gemini returned an empty structured response."
                        )

                    return response.text

                except errors.APIError as exc:
                    monitor.note_error(exc)
                    if exc.code == 503 and attempt < max_attempts - 1:
                        delay = (2 ** attempt) + random.uniform(0, 0.5)
                        await asyncio.sleep(delay)
                        continue

                    if exc.code == 503:
                        raise RuntimeError(
                            "Gemini is temporarily overloaded. "
                            "Please try again shortly."
                        ) from exc

                    if exc.code == 429:
                        raise RuntimeError(
                            "Gemini API rate limit reached. "
                            "Please try again later."
                        ) from exc

                    raise RuntimeError(
                        f"Gemini API request failed (HTTP {exc.code})."
                    ) from exc

            raise RuntimeError(
                "Gemini structured request failed after multiple attempts."
            )

    async def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        """Generate Gemini embeddings for document or query text."""

        if not texts:
            raise ValueError("Embedding input cannot be empty.")

        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("Embedding text cannot be empty.")

        allowed_task_types = {
            "RETRIEVAL_DOCUMENT",
            "RETRIEVAL_QUERY",
        }

        if task_type not in allowed_task_types:
            raise ValueError("Invalid embedding task type.")

        embedding_model = settings.GEMINI_EMBEDDING_MODEL
        async with self._monitor_request(
            "embed_texts",
            embedding_model,
        ) as monitor:
            try:
                response = await monitor.call(
                    self.client.aio.models.embed_content,
                    model=embedding_model,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=(
                            settings.GEMINI_EMBEDDING_DIMENSIONS
                        ),
                    ),
                )

                embeddings = response.embeddings if response else None

                if not embeddings:
                    raise RuntimeError(
                        "Gemini returned no embeddings."
                    )

                if len(embeddings) != len(texts):
                    raise RuntimeError(
                        "Gemini returned an unexpected number of embeddings."
                    )

                vectors = []

                for embedding in embeddings:
                    values = embedding.values if embedding else None

                    if not values:
                        raise RuntimeError(
                            "Gemini returned an invalid embedding."
                        )

                    vectors.append([float(value) for value in values])

                return vectors

            except RuntimeError as exc:
                monitor.note_error(exc)
                raise
            except Exception as exc:
                monitor.note_error(exc)
                raise RuntimeError(
                    f"Gemini embedding generation failed: {exc}"
                ) from exc