
from typing import Any

from app.agentic.state import AxisWorkflowState
from app.agentic.tools.data_ingestion_tools import load_dataset
from app.core.logging import get_logger
from app.db.session import SessionLocal
from app.services.datasets import DatasetNotFoundError, DatasetService

logger = get_logger(__name__)
dataset_service = DatasetService()


async def dataset_ingestion_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """
    Load a CSV or Excel dataset into the shared AXIS workflow state.

    Managed catalogue IDs are checked and loaded for validation, but the
    dataframe is deliberately kept out of checkpoint state. Downstream nodes
    resolve it locally from the durable, owner-scoped reference. Legacy paths
    retain their original in-memory graph behavior for compatibility.
    """

    existing_tool_results = state.get("tool_results", [])
    dataset_id = state.get("dataset_id")

    # Catalogue IDs are resolved server-side against the workflow owner's
    # account. The browser never supplies a filesystem path.
    if dataset_id:
        user_id = state.get("user_id")
        if not user_id:
            raise DatasetNotFoundError
        with SessionLocal() as db:
            _dataframe, metadata = dataset_service.load_owned_dataset(
                db,
                dataset_id=dataset_id,
                user_id=user_id,
            )
        return {
            "original_df": None,
            "processed_df": None,
            "dataset_reference": None,
            "dataset_metadata": metadata,
            "current_agent": "dataset_ingestion",
            "workflow_status": "dataset_loaded",
            "execution_trace": ["dataset_ingestion"],
            "tool_results": [
                *existing_tool_results,
                {
                    "tool": "dataset_ingestion",
                    "status": "success",
                    "metadata": metadata,
                },
            ],
        }

    original_df = state.get("original_df")
    processed_df = state.get("processed_df")

    # Preserve an already available dataset.
    if original_df is not None or processed_df is not None:
        return {
            "current_agent": "dataset_ingestion",
            "execution_trace": ["dataset_ingestion"],
            "tool_results": [
                *existing_tool_results,
                {
                    "tool": "dataset_ingestion",
                    "status": "skipped",
                    "message": "A dataset is already available.",
                },
            ],
        }

    dataset_reference = state.get("dataset_reference")

    # No dataset file was supplied.
    if not dataset_reference:
        return {
            "current_agent": "dataset_ingestion",
            "execution_trace": ["dataset_ingestion"],
            "tool_results": [
                *existing_tool_results,
                {
                    "tool": "dataset_ingestion",
                    "status": "skipped",
                    "message": "No dataset file was provided.",
                },
            ],
        }

    try:
        dataframe, metadata = load_dataset(dataset_reference)

        return {
            "original_df": dataframe,
            "dataset_metadata": metadata,
            "current_agent": "dataset_ingestion",
            "workflow_status": "dataset_loaded",
            "execution_trace": ["dataset_ingestion"],
            "tool_results": [
                *existing_tool_results,
                {
                    "tool": "dataset_ingestion",
                    "status": "success",
                    "metadata": metadata,
                },
            ],
        }

    except (OSError, ValueError, TypeError, ImportError) as error:
        error_message = (
            "Dataset ingestion failed: Unsupported file format or invalid dataset."
        )
        logger.warning(
            "Dataset ingestion failed at stage=dataset_ingestion (error_type=%s).",
            type(error).__name__,
        )

        existing_errors = state.get("errors", [])

        return {
            "current_agent": "dataset_ingestion",
            "workflow_status": "ingestion_failed",
            "execution_trace": ["dataset_ingestion"],
            "errors": [
                *existing_errors,
                error_message,
            ],
            "tool_results": [
                *existing_tool_results,
                {
                    "tool": "dataset_ingestion",
                    "status": "failed",
                    "message": error_message,
                },
            ],
        }
