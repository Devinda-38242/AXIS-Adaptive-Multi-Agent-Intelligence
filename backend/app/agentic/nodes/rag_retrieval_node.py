from typing import Any

from app.agentic.state import AxisWorkflowState
from app.agentic.tools.rag_tools import retrieve_rag_context


async def rag_retrieval_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """
    Retrieve relevant indexed document context for the workflow.

    RAG is optional. Retrieval failures are recorded without
    stopping the existing AXIS workflow.
    """

    user_request = state.get("user_request", "").strip()
    
    rag_options = state.get("rag_options", {})

    if not isinstance(rag_options, dict):
        rag_options = {}

    if not rag_options.get("enabled", False):
        return {
            "retrieved_context": "",
            "retrieved_documents": [],
            "retrieval_status": "skipped",
            "retrieval_error": None,
            "current_agent": "rag_retrieval",
            "execution_trace": ["rag_retrieval"],
        }

    if not user_request:
        return {
            "retrieved_context": "",
            "retrieved_documents": [],
            "retrieval_status": "skipped",
            "retrieval_error": None,
            "current_agent": "rag_retrieval",
            "execution_trace": ["rag_retrieval"],
        }

    

    try:
        result = await retrieve_rag_context(
            query=user_request,
            limit=rag_options.get("limit", 5),
            document_id=rag_options.get("document_id"),
            score_threshold=rag_options.get(
                "score_threshold",
                0.7,
            ),
        )

        return {
            "retrieved_context": result.get("context", ""),
            "retrieved_documents": result.get("documents", []),
            "retrieval_status": result.get("status", "empty"),
            "retrieval_error": None,
            "current_agent": "rag_retrieval",
            "execution_trace": ["rag_retrieval"],
            "tool_results": [{
                "tool": "rag_retrieval",
                "status": result.get("status", "empty"),
                "source_count": result.get("source_count", 0),
            }],
        }

    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        error_message = str(exc)

        return {
            "retrieved_context": "",
            "retrieved_documents": [],
            "retrieval_status": "error",
            "retrieval_error": error_message,
            "current_agent": "rag_retrieval",
            "execution_trace": ["rag_retrieval"],
            "errors": [
                f"RAG retrieval failed: {error_message}"
            ],
            "tool_results": [{
                "tool": "rag_retrieval",
                "status": "error",
                "message": error_message,
            }],
        }