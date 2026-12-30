"""LangGraph node wrappers that record timings without changing node results."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from functools import wraps
from typing import Any
from uuid import uuid4

from app.core.logging import get_logger
from app.services.monitoring.context import (
    MonitoringContext,
    get_monitoring_context,
    reset_monitoring_context,
    set_monitoring_context,
)
from app.services.monitoring.persistence import (
    persist_node_execution_event,
    persist_node_execution_event_sync,
)

logger = get_logger(__name__)


def _identifier(value: object, max_length: int) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if value and len(value) <= max_length else None


def _context_for_node(
    state: object,
    kwargs: dict[str, Any],
) -> MonitoringContext:
    existing = get_monitoring_context()
    state_values = state if isinstance(state, Mapping) else {}
    config = kwargs.get("config")
    configurable = (
        config.get("configurable", {})
        if isinstance(config, Mapping)
        else {}
    )
    if not isinstance(configurable, Mapping):
        configurable = {}

    return MonitoringContext(
        workflow_id=(
            _identifier(state_values.get("workflow_id"), 36)
            or (existing.workflow_id if existing else None)
        ),
        thread_id=(
            _identifier(state_values.get("thread_id"), 120)
            or _identifier(configurable.get("thread_id"), 120)
            or (existing.thread_id if existing else None)
        ),
    )


def _event_values(
    *,
    event_id: str,
    node_name: str,
    context: MonitoringContext,
    started_at: datetime,
    start_time: float,
    success: bool,
    error_type: str | None,
) -> dict[str, Any]:
    completed_at = datetime.now(UTC)
    completed_at = max(completed_at, started_at)
    return {
        "event_id": event_id,
        "workflow_id": context.workflow_id,
        "thread_id": context.thread_id,
        "node_name": node_name,
        "started_at": started_at,
        "completed_at": completed_at,
        "duration_ms": max(
            0.0,
            (time.perf_counter() - start_time) * 1000,
        ),
        "status": "succeeded" if success else "failed",
        "error_type": None if success else error_type,
    }


def _log_persistence_failure(event_id: str, error: BaseException) -> None:
    logger.warning(
        "Node execution instrumentation failed | event_id=%s category=%s",
        event_id,
        type(error).__name__,
    )


async def _persist_node_event_safely(
    *,
    event_id: str,
    node_name: str,
    context: MonitoringContext,
    started_at: datetime,
    start_time: float,
    success: bool,
    error_type: str | None,
) -> None:
    try:
        values = _event_values(
            event_id=event_id,
            node_name=node_name,
            context=context,
            started_at=started_at,
            start_time=start_time,
            success=success,
            error_type=error_type,
        )
        await persist_node_execution_event(values)
    except asyncio.CancelledError as exc:
        _log_persistence_failure(event_id, exc)
    except Exception as exc:  # noqa: BLE001
        _log_persistence_failure(event_id, exc)


def _persist_node_event_sync_safely(
    *,
    event_id: str,
    node_name: str,
    context: MonitoringContext,
    started_at: datetime,
    start_time: float,
    success: bool,
    error_type: str | None,
) -> None:
    try:
        values = _event_values(
            event_id=event_id,
            node_name=node_name,
            context=context,
            started_at=started_at,
            start_time=start_time,
            success=success,
            error_type=error_type,
        )
        persist_node_execution_event_sync(values)
    except asyncio.CancelledError as exc:
        _log_persistence_failure(event_id, exc)
    except Exception as exc:  # noqa: BLE001
        _log_persistence_failure(event_id, exc)


def instrument_node(node_name: str, node: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap one sync or async node; retries remain owned by LangGraph."""

    if not node_name.strip() or len(node_name) > 64:
        raise ValueError("Node names must be non-empty and at most 64 characters.")

    if inspect.iscoroutinefunction(node):
        @wraps(node)
        async def async_wrapper(state: object, *args: Any, **kwargs: Any) -> Any:
            context = _context_for_node(state, kwargs)
            context_token = set_monitoring_context(context)
            event_id = str(uuid4())
            started_at = datetime.now(UTC)
            start_time = time.perf_counter()
            success = False
            error_type: str | None = None
            try:
                result = await node(state, *args, **kwargs)
            except BaseException as exc:
                error_type = type(exc).__name__
                raise
            else:
                success = True
                return result
            finally:
                try:
                    await _persist_node_event_safely(
                        event_id=event_id,
                        node_name=node_name,
                        context=context,
                        started_at=started_at,
                        start_time=start_time,
                        success=success,
                        error_type=error_type,
                    )
                finally:
                    reset_monitoring_context(context_token)

        return async_wrapper

    @wraps(node)
    def sync_wrapper(state: object, *args: Any, **kwargs: Any) -> Any:
        context = _context_for_node(state, kwargs)
        context_token = set_monitoring_context(context)
        event_id = str(uuid4())
        started_at = datetime.now(UTC)
        start_time = time.perf_counter()
        success = False
        error_type: str | None = None
        try:
            result = node(state, *args, **kwargs)
        except BaseException as exc:
            error_type = type(exc).__name__
            raise
        else:
            success = True
            return result
        finally:
            try:
                _persist_node_event_sync_safely(
                    event_id=event_id,
                    node_name=node_name,
                    context=context,
                    started_at=started_at,
                    start_time=start_time,
                    success=success,
                    error_type=error_type,
                )
            finally:
                reset_monitoring_context(context_token)

    return sync_wrapper
