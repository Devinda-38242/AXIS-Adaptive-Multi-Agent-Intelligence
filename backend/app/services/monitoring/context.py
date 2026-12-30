"""Async-task-local workflow identity for monitoring event correlation."""

from contextvars import ContextVar, Token
from dataclasses import dataclass


@dataclass(frozen=True)
class MonitoringContext:
    """Non-sensitive identifiers propagated while a graph node executes."""

    workflow_id: str | None = None
    thread_id: str | None = None


_monitoring_context: ContextVar[MonitoringContext | None] = ContextVar(
    "axis_monitoring_context",
    default=None,
)


def get_monitoring_context() -> MonitoringContext | None:
    return _monitoring_context.get()


def set_monitoring_context(
    context: MonitoringContext | None,
) -> Token[MonitoringContext | None]:
    return _monitoring_context.set(context)


def reset_monitoring_context(token: Token[MonitoringContext | None]) -> None:
    _monitoring_context.reset(token)
