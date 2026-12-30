"""Best-effort threaded persistence for monitoring records."""

from __future__ import annotations

import asyncio
from typing import Any

from app.core.logging import get_logger

logger = get_logger(__name__)


def _persist_event(model_name: str, values: dict[str, Any]) -> None:
    from app.db.models.llm_usage_event import LLMUsageEvent
    from app.db.models.workflow_node_execution_event import (
        WorkflowNodeExecutionEvent,
    )
    from app.db.session import SessionLocal

    model = {
        "llm_usage": LLMUsageEvent,
        "node_execution": WorkflowNodeExecutionEvent,
    }[model_name]
    with SessionLocal() as db:
        try:
            db.add(model(**values))
            db.commit()
        except Exception:
            db.rollback()
            raise


def _persist_safely_sync(
    model_name: str,
    values: dict[str, Any],
    event_id: str,
) -> None:
    try:
        _persist_event(model_name, values)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Monitoring persistence failed | event_id=%s category=%s",
            event_id,
            type(exc).__name__,
        )


async def _persist_safely(
    model_name: str,
    values: dict[str, Any],
    event_id: str,
) -> None:
    await asyncio.to_thread(
        _persist_safely_sync,
        model_name,
        values,
        event_id,
    )


async def persist_llm_usage_event(values: dict[str, Any]) -> None:
    """Persist one LLM event without allowing storage errors to escape."""

    await _persist_safely(
        "llm_usage",
        values,
        str(values.get("event_id", "unknown")),
    )


async def persist_node_execution_event(values: dict[str, Any]) -> None:
    """Persist one node event without allowing storage errors to escape."""

    await _persist_safely(
        "node_execution",
        values,
        str(values.get("event_id", "unknown")),
    )


def persist_node_execution_event_sync(values: dict[str, Any]) -> None:
    """Best-effort persistence for synchronous LangGraph node wrappers."""

    _persist_safely_sync(
        "node_execution",
        values,
        str(values.get("event_id", "unknown")),
    )
