"""Workflow execution and checkpoint-based recovery orchestration service."""

from __future__ import annotations

import traceback
from collections.abc import Callable
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.base import BaseCheckpointSaver
from sqlalchemy.orm import Session

from app.agentic.graph import build_axis_graph
from app.core.config import settings
from app.core.logging import get_logger
from app.db.models.workflow_execution import WorkflowExecution
from app.schemas.workflow import WorkflowStatus
from app.services.datasets import DatasetNotFoundError, DatasetService
from app.services.workflow.checkpointer import (
    CheckpointManager,
    get_checkpoint_manager,
)
from app.services.workflow.exceptions import (
    CheckpointUnavailableError,
    WorkflowNotResumableError,
)
from app.services.workflow.retry_policy import (
    build_langgraph_retry_policy,
    is_retryable_error,
)
from app.services.workflow.workflow_service import WorkflowService

logger = get_logger(__name__)


class _NodeExecutionContext(BaseCallbackHandler):
    """Capture LangGraph's node identity without retaining node inputs."""

    def __init__(self) -> None:
        self._nodes_by_run: dict[UUID, str] = {}
        self.failed_node: str | None = None

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(metadata, dict):
            return
        node_name = metadata.get("langgraph_node")
        if isinstance(node_name, str) and node_name:
            self._nodes_by_run[run_id] = node_name

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        node_name = self._nodes_by_run.get(run_id)
        if node_name is not None:
            self.failed_node = node_name

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._nodes_by_run.pop(run_id, None)


def _safe_exception_message(exc: BaseException) -> str:
    """Avoid logging free-form exception text that may contain private inputs."""

    return f"{type(exc).__name__}: <details redacted>"


def _safe_traceback(exc: BaseException) -> str:
    """Format exception frames while omitting untrusted exception messages."""

    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or (
            current.__context__ if not current.__suppress_context__ else None
        )

    output: list[str] = []
    for index, chained_exc in enumerate(reversed(chain)):
        if index:
            output.append("The above exception was the direct cause of the following exception:\n")
        output.append("Traceback (most recent call last):\n")
        if chained_exc.__traceback__ is not None:
            output.extend(traceback.format_tb(chained_exc.__traceback__))
        output.append(f"{_safe_exception_message(chained_exc)}\n")
    return "".join(output).rstrip()


class WorkflowRecoveryService:
    """
    Coordinate durable LangGraph execution, checkpoint inspection, and safe
    recovery for AXIS workflows.
    """

    def __init__(
        self,
        workflow_service: WorkflowService | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        graph_builder: Callable[..., Any] = build_axis_graph,
        dataset_service: DatasetService | None = None,
    ) -> None:
        self.workflow_service = workflow_service or WorkflowService()
        self._checkpoint_manager = checkpoint_manager or get_checkpoint_manager()
        self._injected_checkpointer = checkpointer
        self._graph_builder = graph_builder
        self._dataset_service = dataset_service or DatasetService()

    def _resolve_checkpointer(self) -> BaseCheckpointSaver | None:
        if self._injected_checkpointer is not None:
            return self._injected_checkpointer

        if not settings.WORKFLOW_CHECKPOINT_ENABLED:
            return None

        return self._checkpoint_manager.get_checkpointer()

    def _build_graph(self) -> Any:
        checkpointer = self._resolve_checkpointer()
        retry_policy = build_langgraph_retry_policy()
        return self._graph_builder(
            checkpointer=checkpointer,
            retry_policy=retry_policy,
        )

    def _thread_config(self, thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    def get_workflow(
        self,
        db: Session,
        workflow_id: str,
        user_id: str,
    ) -> WorkflowExecution:
        return self.workflow_service.get_workflow(
            db=db,
            workflow_id=workflow_id,
            user_id=user_id,
        )

    def can_resume(
        self,
        db: Session,
        workflow_id: str,
        user_id: str,
    ) -> bool:
        if not settings.WORKFLOW_RECOVERY_ENABLED:
            return False
        return self.workflow_service.can_resume(
            db=db,
            workflow_id=workflow_id,
            user_id=user_id,
        )

    async def execute_workflow(
        self,
        db: Session,
        *,
        workflow: WorkflowExecution,
        initial_state: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Execute a newly created workflow with durable checkpointing and node-level
        retries, updating execution status consistently.
        """

        self.workflow_service.claim_for_execution(
            db=db,
            workflow_id=workflow.workflow_id,
            user_id=workflow.user_id,
            is_recovery=False,
        )

        enriched_state = {
            **initial_state,
            "workflow_id": workflow.workflow_id,
            "thread_id": workflow.thread_id,
        }
        execution_context = _NodeExecutionContext()
        config = {
            **self._thread_config(workflow.thread_id),
            "callbacks": [execution_context],
        }

        try:
            graph = self._build_graph()
            result = await graph.ainvoke(enriched_state, config=config)

            final_response = result.get("final_response")
            if not isinstance(final_response, str) or not final_response.strip():
                raise RuntimeError("AXIS workflow did not produce a valid response.")

            self.workflow_service.transition_status(
                db=db,
                workflow_id=workflow.workflow_id,
                target_status=WorkflowStatus.COMPLETED,
                stage=result.get("current_agent", "response"),
                final_response=final_response,
                event="workflow_completed",
            )
            logger.info(
                "Workflow completed | workflow_id=%s thread_id=%s",
                workflow.workflow_id,
                workflow.thread_id,
            )
            return result

        except CheckpointUnavailableError:
            self.workflow_service.transition_status(
                db=db,
                workflow_id=workflow.workflow_id,
                target_status=WorkflowStatus.INTERRUPTED,
                error="Checkpoint storage unavailable during execution.",
                error_type="CheckpointUnavailableError",
                event="workflow_interrupted",
            )
            raise

        except Exception as exc:
            retryable = is_retryable_error(exc)
            # Transient failures after exhausting automatic node retries remain INTERRUPTED
            # if recovery is enabled; permanent failures transition directly to FAILED.
            target_status = (
                WorkflowStatus.INTERRUPTED
                if (retryable and settings.WORKFLOW_RECOVERY_ENABLED)
                else WorkflowStatus.FAILED
            )
            failed_node = self._infer_failed_node(exc, execution_context)
            self.workflow_service.transition_status(
                db=db,
                workflow_id=workflow.workflow_id,
                target_status=target_status,
                failed_node=failed_node,
                error=_safe_exception_message(exc),
                error_type=type(exc).__name__,
                event=(
                    "workflow_interrupted"
                    if target_status == WorkflowStatus.INTERRUPTED
                    else "workflow_failed"
                ),
            )
            logger.error(
                "Workflow stopped | workflow_id=%s thread_id=%s status=%s "
                "node=%s error_message=%s\n%s",
                workflow.workflow_id,
                workflow.thread_id,
                target_status.value,
                failed_node,
                _safe_exception_message(exc),
                _safe_traceback(exc),
            )
            raise

    async def resume_workflow(
        self,
        db: Session,
        *,
        workflow_id: str,
        user_id: str,
    ) -> tuple[WorkflowExecution, dict[str, Any]]:
        """
        Resume an eligible INTERRUPTED or PENDING workflow from its latest
        durable LangGraph checkpoint (or persisted original_input if no
        checkpoint was committed before interruption).
        """

        if not settings.WORKFLOW_RECOVERY_ENABLED:
            raise WorkflowNotResumableError("Workflow recovery is disabled.")

        workflow = self.workflow_service.claim_for_execution(
            db=db,
            workflow_id=workflow_id,
            user_id=user_id,
            is_recovery=True,
        )

        config = self._thread_config(workflow.thread_id)
        execution_context = _NodeExecutionContext()

        try:
            graph = self._build_graph()
            saved_state = await graph.aget_state(config)
            has_checkpoint = bool(
                saved_state is not None
                and getattr(saved_state, "values", None)
            )
            has_pending_nodes = bool(
                saved_state is not None and getattr(saved_state, "next", None)
            )

            persisted_input = workflow.original_input or {}
            saved_values = (
                saved_state.values
                if saved_state is not None and isinstance(saved_state.values, dict)
                else {}
            )
            dataset_id = persisted_input.get("dataset_id") or saved_values.get("dataset_id")
            if dataset_id:
                if not isinstance(dataset_id, str):
                    raise DatasetNotFoundError
                # The workflow record's owner is authoritative during recovery.
                # Re-resolve from durable storage so recovery does not depend on
                # an old process's temporary path or dataframe instance.
                self._dataset_service.ensure_owned_dataset_available(
                    db,
                    dataset_id=dataset_id,
                    user_id=workflow.user_id,
                )
                if has_checkpoint and has_pending_nodes:
                    refreshed_state = {
                        "dataset_id": dataset_id,
                        "user_id": workflow.user_id,
                        "original_df": None,
                        "processed_df": None,
                        "trained_model": None,
                    }
                    last_node = saved_values.get("current_agent")
                    update_kwargs = (
                        {"as_node": last_node}
                        if isinstance(last_node, str) and last_node
                        else {}
                    )
                    config = await graph.aupdate_state(
                        config,
                        refreshed_state,
                        **update_kwargs,
                    )

            if has_checkpoint and has_pending_nodes:
                # Verified LangGraph 1.3.5 semantics: ainvoke(None, config=...) resumes
                # directly from the saved checkpoint without re-running completed nodes.
                logger.info(
                    "Resuming workflow from checkpoint | workflow_id=%s thread_id=%s next=%s",
                    workflow.workflow_id,
                    workflow.thread_id,
                    saved_state.next,
                )
                result = await graph.ainvoke(
                    None,
                    config={**config, "callbacks": [execution_context]},
                )
            elif workflow.original_input:
                # Fallback when failure occurred before the first checkpoint was saved.
                logger.info(
                    "Resuming workflow from persisted original_input | workflow_id=%s thread_id=%s",
                    workflow.workflow_id,
                    workflow.thread_id,
                )
                replay_input = {
                    **workflow.original_input,
                    "workflow_id": workflow.workflow_id,
                    "thread_id": workflow.thread_id,
                    "user_id": workflow.user_id,
                }
                if dataset_id:
                    replay_input["dataset_id"] = dataset_id
                result = await graph.ainvoke(
                    replay_input,
                    config={**config, "callbacks": [execution_context]},
                )
            elif has_checkpoint and not has_pending_nodes:
                # Graph already completed in checkpoint store; sync metadata idempotently.
                result = dict(saved_state.values)
            else:
                raise CheckpointUnavailableError(
                    "No durable checkpoint or persisted input is available to resume this workflow."
                )

            final_response = result.get("final_response")
            if not isinstance(final_response, str) or not final_response.strip():
                raise RuntimeError("Recovered workflow did not produce a valid response.")

            updated = self.workflow_service.transition_status(
                db=db,
                workflow_id=workflow.workflow_id,
                target_status=WorkflowStatus.COMPLETED,
                stage=result.get("current_agent", "response"),
                final_response=final_response,
                event="workflow_recovered_and_completed",
            )
            logger.info(
                "Workflow recovered | workflow_id=%s thread_id=%s recovery_attempts=%d",
                updated.workflow_id,
                updated.thread_id,
                updated.recovery_attempts,
            )
            return updated, result

        except CheckpointUnavailableError:
            self.workflow_service.transition_status(
                db=db,
                workflow_id=workflow.workflow_id,
                target_status=WorkflowStatus.INTERRUPTED,
                error="Checkpoint unavailable during recovery attempt.",
                error_type="CheckpointUnavailableError",
                event="recovery_checkpoint_unavailable",
            )
            raise

        except Exception as exc:
            retryable = is_retryable_error(exc)
            target_status = (
                WorkflowStatus.INTERRUPTED
                if (retryable and workflow.recovery_attempts < max(1, workflow.max_retries))
                else WorkflowStatus.FAILED
            )
            self.workflow_service.transition_status(
                db=db,
                workflow_id=workflow.workflow_id,
                target_status=target_status,
                failed_node=self._infer_failed_node(exc, execution_context),
                error=_safe_exception_message(exc),
                error_type=type(exc).__name__,
                event=(
                    "recovery_interrupted"
                    if target_status == WorkflowStatus.INTERRUPTED
                    else "recovery_failed"
                ),
            )
            logger.error(
                "Workflow recovery failed | workflow_id=%s thread_id=%s status=%s "
                "node=%s error_message=%s\n%s",
                workflow.workflow_id,
                workflow.thread_id,
                target_status.value,
                self._infer_failed_node(exc, execution_context),
                _safe_exception_message(exc),
                _safe_traceback(exc),
            )
            raise

    def _infer_failed_node(
        self,
        exc: BaseException,
        execution_context: _NodeExecutionContext,
    ) -> str | None:
        if execution_context.failed_node:
            return execution_context.failed_node
        node = getattr(exc, "node", None)
        if isinstance(node, str) and node.strip():
            return node
        return None
