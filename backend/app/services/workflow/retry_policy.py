"""Retry classification, exponential backoff calculation, and LangGraph RetryPolicy."""

from __future__ import annotations

import asyncio
from email.utils import parsedate_to_datetime
import random
import re
from typing import Any, Awaitable, Callable, TypeVar

from google.genai import errors as genai_errors
import httpx
from langgraph.types import RetryPolicy
from pydantic import ValidationError
from sqlalchemy.exc import OperationalError, TimeoutError as SATimeoutError

from app.core.config import settings
from app.core.logging import get_logger
from app.services.workflow.exceptions import (
    PermanentWorkflowError,
    TransientWorkflowError,
)

logger = get_logger(__name__)

T = TypeVar("T")

RETRYABLE_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

_RETRYABLE_RUNTIME_KEYWORDS = (
    "temporarily overloaded",
    "temporarily unavailable",
    "rate limit",
    "service unavailable",
    "timeout",
    "timed out",
    "connection reset",
    "connection refused",
    "connection aborted",
    "http 429",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
)

_NON_RETRYABLE_TYPES = (
    PermanentWorkflowError,
    ValidationError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    NotImplementedError,
    PermissionError,
    FileNotFoundError,
)

_RETRYABLE_TYPES = (
    TransientWorkflowError,
    TimeoutError,
    ConnectionError,
    httpx.TimeoutException,
    httpx.NetworkError,
    OperationalError,
    SATimeoutError,
)


def extract_retry_after_seconds(exc: BaseException) -> float | None:
    """Extract a Retry-After delay (seconds) from an exception if available."""

    if isinstance(exc, TransientWorkflowError) and exc.retry_after is not None:
        return max(0.0, float(exc.retry_after))

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is None:
        headers = getattr(exc, "headers", None)

    if headers is None:
        return None

    raw_value: Any = None
    for key in ("retry-after", "Retry-After"):
        if hasattr(headers, "get"):
            raw_value = headers.get(key)
            if raw_value is not None:
                break

    if raw_value is None:
        return None

    text = str(raw_value).strip()
    if not text:
        return None

    # Numeric delta-seconds form.
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return max(0.0, float(text))

    # HTTP-date form.
    try:
        target = parsedate_to_datetime(text)
        from datetime import datetime, timezone

        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        delta = (target - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


def _extract_http_status(exc: BaseException) -> int | None:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code

    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code

    response = getattr(exc, "response", None)
    resp_status = getattr(response, "status_code", None) if response is not None else None
    if isinstance(resp_status, int):
        return resp_status

    return None


def is_retryable_error(exc: BaseException) -> bool:
    """
    Classify whether an exception represents a transient, retryable failure.

    Permanent errors (validation, bad input, missing config, unsupported formats,
    business logic errors) strictly return False.
    """

    if isinstance(exc, _NON_RETRYABLE_TYPES):
        return False

    if isinstance(exc, _RETRYABLE_TYPES):
        return True

    if isinstance(exc, genai_errors.APIError):
        status = _extract_http_status(exc)
        return status in RETRYABLE_HTTP_STATUS_CODES

    status = _extract_http_status(exc)
    if status is not None:
        return status in RETRYABLE_HTTP_STATUS_CODES

    if isinstance(exc, RuntimeError):
        lowered = str(exc).lower()
        return any(keyword in lowered for keyword in _RETRYABLE_RUNTIME_KEYWORDS)

    return False


def calculate_backoff_delay(
    attempt: int,
    *,
    initial_delay: float | None = None,
    max_delay: float | None = None,
    backoff_multiplier: float | None = None,
    jitter: bool | None = None,
    retry_after: float | None = None,
    rng: random.Random | None = None,
) -> float:
    """
    Compute exponential backoff delay for a retry attempt (1-indexed).

    Respects Retry-After when provided (bounded by max_delay).
    Applies bounded full-range jitter when enabled.
    """

    if attempt < 1:
        raise ValueError("Retry attempt must be >= 1.")

    init_delay = (
        settings.WORKFLOW_INITIAL_RETRY_DELAY
        if initial_delay is None
        else initial_delay
    )
    cap_delay = (
        settings.WORKFLOW_MAX_RETRY_DELAY
        if max_delay is None
        else max_delay
    )
    multiplier = (
        settings.WORKFLOW_RETRY_BACKOFF_MULTIPLIER
        if backoff_multiplier is None
        else backoff_multiplier
    )
    use_jitter = (
        settings.WORKFLOW_RETRY_JITTER
        if jitter is None
        else jitter
    )

    base = min(cap_delay, init_delay * (multiplier ** (attempt - 1)))

    if retry_after is not None and retry_after > 0:
        delay = min(cap_delay, max(base, retry_after))
    else:
        delay = base

    if use_jitter and delay > 0:
        generator = rng or random
        # Multiplicative jitter in [0.5, 1.0] keeps delay bounded and predictable.
        jitter_factor = generator.uniform(0.5, 1.0)
        delay = min(cap_delay, delay * jitter_factor)

    return round(max(0.0, delay), 4)


def build_langgraph_retry_policy(
    *,
    max_retries: int | None = None,
    initial_delay: float | None = None,
    max_delay: float | None = None,
    backoff_multiplier: float | None = None,
    jitter: bool | None = None,
) -> RetryPolicy:
    """Build a LangGraph RetryPolicy aligned with AXIS retry classification."""

    retries = settings.WORKFLOW_MAX_RETRIES if max_retries is None else max_retries
    # LangGraph max_attempts counts initial attempt + retries.
    max_attempts = max(1, retries + 1)

    return RetryPolicy(
        initial_interval=(
            settings.WORKFLOW_INITIAL_RETRY_DELAY
            if initial_delay is None
            else initial_delay
        ),
        backoff_factor=(
            settings.WORKFLOW_RETRY_BACKOFF_MULTIPLIER
            if backoff_multiplier is None
            else backoff_multiplier
        ),
        max_interval=(
            settings.WORKFLOW_MAX_RETRY_DELAY
            if max_delay is None
            else max_delay
        ),
        max_attempts=max_attempts,
        jitter=settings.WORKFLOW_RETRY_JITTER if jitter is None else jitter,
        retry_on=is_retryable_error,
    )


async def execute_with_retry(
    func: Callable[[], Awaitable[T]],
    *,
    max_retries: int | None = None,
    initial_delay: float | None = None,
    max_delay: float | None = None,
    backoff_multiplier: float | None = None,
    jitter: bool | None = None,
    on_retry: Callable[[int, BaseException, float], Any] | None = None,
    sleep_func: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    context: dict[str, Any] | None = None,
) -> tuple[T, int]:
    """
    Execute an async operation with bounded exponential backoff retries.

    Returns (result, retry_count). Re-raises immediately on non-retryable errors
    or after exhausting max_retries.
    """

    limit = settings.WORKFLOW_MAX_RETRIES if max_retries is None else max_retries
    if limit < 0:
        raise ValueError("max_retries must be >= 0.")

    retries_used = 0

    while True:
        try:
            result = await func()
            return result, retries_used
        except Exception as exc:
            if not is_retryable_error(exc):
                logger.warning(
                    "Non-retryable workflow error encountered (%s): %s | context=%s",
                    type(exc).__name__,
                    exc,
                    context or {},
                )
                raise

            if retries_used >= limit:
                logger.error(
                    "Workflow retries exhausted after %d attempt(s) (%s): %s | context=%s",
                    retries_used,
                    type(exc).__name__,
                    exc,
                    context or {},
                )
                raise

            retries_used += 1
            retry_after = extract_retry_after_seconds(exc)
            delay = calculate_backoff_delay(
                retries_used,
                initial_delay=initial_delay,
                max_delay=max_delay,
                backoff_multiplier=backoff_multiplier,
                jitter=jitter,
                retry_after=retry_after,
            )

            logger.warning(
                "Transient workflow error (%s); scheduling retry %d/%d in %.3fs | context=%s",
                type(exc).__name__,
                retries_used,
                limit,
                delay,
                context or {},
            )

            if on_retry is not None:
                on_retry(retries_used, exc, delay)

            if delay > 0:
                await sleep_func(delay)
