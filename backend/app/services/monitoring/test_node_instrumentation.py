"""Tests for state-safe, retry-compatible LangGraph node instrumentation."""

import asyncio
from typing import TypedDict
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.types import RetryPolicy

from app.agentic.graph import build_axis_graph
from app.services.monitoring import node_instrumentation as instrumentation
from app.services.monitoring.context import get_monitoring_context
from app.services.monitoring.node_instrumentation import instrument_node
from app.services.workflow.retry_policy import build_langgraph_retry_policy


@pytest.mark.asyncio
async def test_async_wrapper_preserves_result_and_records_context(monkeypatch):
    events: list[dict] = []

    async def record(values):
        events.append(values)

    monkeypatch.setattr(
        instrumentation,
        "persist_node_execution_event",
        record,
    )
    clock_values = iter((1.0, 1.025))
    monkeypatch.setattr(
        instrumentation.time,
        "perf_counter",
        lambda: next(clock_values),
    )
    expected = {"output": "private"}

    async def node(state):
        context = get_monitoring_context()
        assert context.workflow_id == state["workflow_id"]
        return expected

    wrapped = instrument_node("analytics", node)
    result = await wrapped(
        {"workflow_id": "wf-1", "thread_id": "thread-1"}
    )

    assert result is expected
    assert get_monitoring_context() is None
    assert len(events) == 1
    assert events[0]["workflow_id"] == "wf-1"
    assert events[0]["thread_id"] == "thread-1"
    assert events[0]["node_name"] == "analytics"
    assert events[0]["status"] == "succeeded"
    assert events[0]["duration_ms"] == pytest.approx(25.0)
    assert "private" not in repr(events[0])


@pytest.mark.asyncio
async def test_async_wrapper_records_failure_without_changing_exception(monkeypatch):
    events: list[dict] = []
    monkeypatch.setattr(
        instrumentation,
        "persist_node_execution_event",
        AsyncMock(side_effect=lambda values: events.append(values)),
    )
    failure = ValueError("private workflow input")

    async def node(_state):
        raise failure

    with pytest.raises(ValueError) as error:
        await instrument_node("response", node)({"workflow_id": "wf-2"})

    assert error.value is failure
    assert events[0]["status"] == "failed"
    assert events[0]["error_type"] == "ValueError"
    assert "private workflow input" not in repr(events[0])
    assert get_monitoring_context() is None


@pytest.mark.asyncio
async def test_async_persistence_failure_does_not_change_node_result(monkeypatch):
    async def fail_to_record(_values):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(
        instrumentation,
        "persist_node_execution_event",
        fail_to_record,
    )

    async def node(state):
        return state

    state = {"value": "unchanged"}
    assert await instrument_node("response", node)(state) is state


@pytest.mark.asyncio
async def test_persistence_cancellation_does_not_replace_successful_node_result(
    monkeypatch,
):
    async def cancel_persistence(_values):
        raise asyncio.CancelledError()

    monkeypatch.setattr(
        instrumentation,
        "persist_node_execution_event",
        cancel_persistence,
    )

    async def node(_state):
        return "node result"

    assert await instrument_node("response", node)({}) == "node result"
    assert get_monitoring_context() is None


@pytest.mark.asyncio
async def test_persistence_cancellation_does_not_replace_node_exception(
    monkeypatch,
):
    async def cancel_persistence(_values):
        raise asyncio.CancelledError()

    monkeypatch.setattr(
        instrumentation,
        "persist_node_execution_event",
        cancel_persistence,
    )
    failure = ValueError("original node failure")

    async def node(_state):
        raise failure

    with pytest.raises(ValueError) as error:
        await instrument_node("analytics", node)({})

    assert error.value is failure
    assert get_monitoring_context() is None


@pytest.mark.asyncio
async def test_node_cancellation_still_propagates_after_persistence(monkeypatch):
    events: list[dict] = []

    async def record(values):
        events.append(values)

    monkeypatch.setattr(
        instrumentation,
        "persist_node_execution_event",
        record,
    )

    async def node(_state):
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await instrument_node("analytics", node)({})

    assert events[0]["status"] == "failed"
    assert events[0]["error_type"] == "CancelledError"
    assert get_monitoring_context() is None


def test_sync_persistence_cancellation_does_not_replace_node_result(
    monkeypatch,
):
    def cancel_persistence(_values):
        raise asyncio.CancelledError()

    monkeypatch.setattr(
        instrumentation,
        "persist_node_execution_event_sync",
        cancel_persistence,
    )
    state = {"value": "synchronous result"}

    def node(_state):
        return state

    assert instrument_node("response", node)({}) is state
    assert get_monitoring_context() is None


def test_sync_persistence_cancellation_does_not_replace_node_exception(
    monkeypatch,
):
    def cancel_persistence(_values):
        raise asyncio.CancelledError()

    monkeypatch.setattr(
        instrumentation,
        "persist_node_execution_event_sync",
        cancel_persistence,
    )
    failure = ValueError("original sync node failure")

    def node(_state):
        raise failure

    with pytest.raises(ValueError) as error:
        instrument_node("analytics", node)({})

    assert error.value is failure
    assert get_monitoring_context() is None


@pytest.mark.asyncio
async def test_concurrent_node_contexts_are_isolated(monkeypatch):
    events: list[dict] = []

    async def record(values):
        events.append(values)

    monkeypatch.setattr(
        instrumentation,
        "persist_node_execution_event",
        record,
    )

    async def node(state):
        await asyncio.sleep(0)
        context = get_monitoring_context()
        return context.workflow_id, state["thread_id"]

    wrapped = instrument_node("analytics", node)
    results = await asyncio.gather(
        wrapped({"workflow_id": "wf-a", "thread_id": "thread-a"}),
        wrapped({"workflow_id": "wf-b", "thread_id": "thread-b"}),
    )

    assert results == [
        ("wf-a", "thread-a"),
        ("wf-b", "thread-b"),
    ]
    assert {event["workflow_id"] for event in events} == {"wf-a", "wf-b"}
    assert {event["thread_id"] for event in events} == {
        "thread-a",
        "thread-b",
    }


def test_sync_wrapper_preserves_result_and_records(monkeypatch):
    event_writer = Mock()
    monkeypatch.setattr(
        instrumentation,
        "persist_node_execution_event_sync",
        event_writer,
    )

    def node(state):
        return state

    state = {"value": 1}
    assert instrument_node("dataset_ingestion", node)(state) is state
    event_writer.assert_called_once()
    event = event_writer.call_args.args[0]
    assert event["status"] == "succeeded"
    assert event["node_name"] == "dataset_ingestion"


class _GraphState(TypedDict, total=False):
    workflow_id: str
    thread_id: str
    output: str
    observed_thread_id: str


@pytest.mark.asyncio
async def test_wrapped_node_is_langgraph_compatible_with_retry_policy(monkeypatch):
    events: list[dict] = []

    async def record(values):
        events.append(values)

    monkeypatch.setattr(
        instrumentation,
        "persist_node_execution_event",
        record,
    )
    attempts = 0

    async def node(state: _GraphState) -> dict[str, str]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("retry once")
        return {"output": state["workflow_id"]}

    graph_builder = StateGraph(_GraphState)
    graph_builder.add_node(
        "monitored",
        instrument_node("monitored", node),
        retry_policy=build_langgraph_retry_policy(
            max_retries=1,
            initial_delay=0.0,
            jitter=False,
        ),
    )
    graph_builder.set_entry_point("monitored")
    graph_builder.add_edge("monitored", END)
    graph = graph_builder.compile()

    result = await graph.ainvoke(
        {"workflow_id": "wf-graph", "thread_id": "t-graph"}
    )

    assert result["output"] == "wf-graph"
    assert attempts == 2
    assert [event["status"] for event in events] == ["failed", "succeeded"]
    assert all(event["workflow_id"] == "wf-graph" for event in events)


@pytest.mark.asyncio
async def test_thread_id_is_captured_from_langgraph_config(monkeypatch):
    events: list[dict] = []

    async def record(values):
        events.append(values)

    monkeypatch.setattr(
        instrumentation,
        "persist_node_execution_event",
        record,
    )

    async def node(
        _state: _GraphState,
        config: RunnableConfig,
    ) -> dict[str, str]:
        context = get_monitoring_context()
        assert config["configurable"]["thread_id"] == "thread-from-config"
        assert context is not None
        return {"observed_thread_id": context.thread_id}

    graph_builder = StateGraph(_GraphState)
    graph_builder.add_node("monitored", instrument_node("monitored", node))
    graph_builder.set_entry_point("monitored")
    graph_builder.add_edge("monitored", END)
    graph = graph_builder.compile()

    result = await graph.ainvoke(
        {},
        config={"configurable": {"thread_id": "thread-from-config"}},
    )

    assert result["observed_thread_id"] == "thread-from-config"
    assert events[0]["thread_id"] == "thread-from-config"


def test_axis_graph_still_compiles_with_monitored_registered_nodes():
    graph = build_axis_graph(retry_policy=RetryPolicy(max_attempts=2))

    assert graph is not None
    assert {
        "dataset_ingestion",
        "orchestrator",
        "rag_retrieval",
        "data_understanding",
        "data_processing",
        "analytics",
        "prediction",
        "visualization",
        "research",
        "reporting",
        "response",
    }.issubset(graph.get_graph().nodes)

