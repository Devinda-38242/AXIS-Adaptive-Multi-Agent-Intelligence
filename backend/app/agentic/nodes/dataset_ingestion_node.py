
from typing import Any

from app.agentic.state import AxisWorkflowState
from app.agentic.tools.data_ingestion_tools import load_dataset
from app.core.logging import get_logger

logger = get_logger(__name__)


async def dataset_ingestion_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """
    Load a CSV or Excel dataset into the shared AXIS workflow state.

    Existing DataFrames are preserved. Loading errors are recorded
    in workflow state without crashing the workflow.
    """

    original_df = state.get("original_df")
    processed_df = state.get("processed_df")

    existing_tool_results = state.get("tool_results", [])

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
        df, metadata = load_dataset(dataset_reference)

        return {
            "original_df": df,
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
