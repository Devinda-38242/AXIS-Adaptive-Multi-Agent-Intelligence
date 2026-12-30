"""SQLite-only tests for monitoring event models and best-effort writes."""

import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, inspect, text

from app.db.base import Base
from app.db.models.llm_usage_event import LLMUsageEvent
from app.db.models.workflow_node_execution_event import (
    WorkflowNodeExecutionEvent,
)
from app.services.monitoring import persistence


@pytest.mark.asyncio
async def test_llm_persistence_failure_is_logged_without_escaping(monkeypatch, caplog):
    def fail(_model_name, _values):
        raise RuntimeError("sensitive database detail")

    monkeypatch.setattr(persistence, "_persist_event", fail)
    await persistence.persist_llm_usage_event(
        {"event_id": "event-1", "request_id": "request-1"}
    )

    assert "event_id=event-1" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "sensitive database detail" not in caplog.text


def test_sync_node_persistence_failure_is_logged_without_escaping(
    monkeypatch,
    caplog,
):
    monkeypatch.setattr(
        persistence,
        "_persist_event",
        lambda *_args: (_ for _ in ()).throw(ValueError("secret")),
    )

    persistence.persist_node_execution_event_sync({"event_id": "node-1"})

    assert "event_id=node-1" in caplog.text
    assert "ValueError" in caplog.text
    assert "secret" not in caplog.text


def test_event_models_create_and_persist_without_workflow_foreign_keys():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    now = datetime.now(UTC)
    with engine.begin() as connection:
        connection.execute(
            LLMUsageEvent.__table__.insert().values(
                event_id="llm-event",
                request_id="logical-request",
                model_name="gemini-test",
                operation_type="generate_text",
                started_at=now,
                completed_at=now,
                duration_ms=0.1,
                attempt_count=1,
                success=True,
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                cached_content_tokens=None,
                thoughts_tokens=None,
                tool_use_prompt_tokens=None,
                workflow_id="not-enforced-by-fk",
                thread_id=None,
                created_at=now,
            )
        )
        connection.execute(
            WorkflowNodeExecutionEvent.__table__.insert().values(
                event_id="node-event",
                workflow_id="not-enforced-by-fk",
                thread_id="thread",
                node_name="analytics",
                started_at=now,
                completed_at=now,
                duration_ms=0.1,
                status="succeeded",
                error_type=None,
                created_at=now,
            )
        )
        assert connection.scalar(
            text("SELECT count(*) FROM llm_usage_events")
        ) == 1
        assert connection.scalar(
            text("SELECT count(*) FROM workflow_node_execution_events")
        ) == 1

    inspector = inspect(engine)
    assert inspector.get_foreign_keys("llm_usage_events") == []
    assert inspector.get_foreign_keys("workflow_node_execution_events") == []
    assert "final_response" not in {
        column["name"] for column in inspector.get_columns("llm_usage_events")
    }
    engine.dispose()


def test_monitoring_migration_upgrade_and_downgrade_are_reversible():
    migration_path = (
        Path(__file__).resolve().parents[3]
        / "migrations"
        / "versions"
        / "a4b9d1c7e325_add_monitoring_event_tables.py"
    )
    spec = importlib.util.spec_from_file_location(
        "axis_monitoring_migration",
        migration_path,
    )
    assert spec is not None and spec.loader is not None
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)

    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        context = MigrationContext.configure(connection)
        with Operations.context(context):
            migration.upgrade()

        inspector = inspect(connection)
        assert "llm_usage_events" in inspector.get_table_names()
        assert "workflow_node_execution_events" in inspector.get_table_names()
        assert {
            index["name"] for index in inspector.get_indexes("llm_usage_events")
        } >= {
            "ix_llm_usage_created_at",
            "ix_llm_usage_model_created",
            "ix_llm_usage_operation_created",
            "ix_llm_usage_workflow_created",
        }

        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert "llm_usage_events" not in inspect(connection).get_table_names()
        assert (
            "workflow_node_execution_events"
            not in inspect(connection).get_table_names()
        )
    engine.dispose()
