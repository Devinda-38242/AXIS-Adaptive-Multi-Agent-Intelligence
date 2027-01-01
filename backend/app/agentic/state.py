
from operator import add
from typing import Annotated, Any, NotRequired, TypedDict


class AxisWorkflowState(TypedDict):
    """
    Shared state for AXIS LangGraph workflows.

    Stores user requests, dataset information, agent configurations,
    structured results, and workflow execution information.
    """

    # 1. Request information
    user_request: str
    task_type: NotRequired[str]
    execution_plan: NotRequired[list[str]]
    dataset_requirement_unmet: NotRequired[bool]
    dataset_ingestion_failed: NotRequired[bool]
    
    # 2. Persistent conversation context
    user_id: NotRequired[str]
    session_id: NotRequired[str]
    dataset_id: NotRequired[str]
    conversation_history: NotRequired[list[dict[str, Any]]]
    relevant_memories: NotRequired[list[dict[str, Any]]]

    # 2b. Workflow recovery & execution metadata (Phase 04.4)
    workflow_id: NotRequired[str]
    thread_id: NotRequired[str]
    failed_node: NotRequired[str]
    retry_count: NotRequired[int]

    # 3. Dataset information
    # Runtime-only compatibility fields for legacy, non-checkpointed callers.
    # Authenticated dataset workflows persist only dataset_id and metadata.
    original_df: NotRequired[Any]
    processed_df: NotRequired[Any]
    dataset_reference: NotRequired[str]
    dataset_profile: NotRequired[dict[str, Any]]
    dataset_metadata: NotRequired[dict[str, Any]]

    # 4. Agent configurations
    analysis_options: NotRequired[dict[str, Any]]
    prediction_config: NotRequired[dict[str, Any]]
    chart_requests: NotRequired[list[dict[str, Any]]]
    research_query: NotRequired[str]
    processing_options: NotRequired[dict[str, Any]]
    research_options: NotRequired[dict[str, Any]]
    
     # 5. RAG document context
    retrieved_context: NotRequired[str]
    retrieved_documents: NotRequired[list[dict[str, Any]]]
    retrieval_status: NotRequired[str]
    retrieval_error: NotRequired[str | None]
    rag_options: NotRequired[dict[str, Any]]

    # 6. Specialised agent results
    data_understanding_result: NotRequired[Any]
    data_processing_result: NotRequired[Any]
    analytics_result: NotRequired[Any]
    prediction_result: NotRequired[Any]
    visualization_result: NotRequired[Any]
    research_result: NotRequired[Any]
    reporting_result: NotRequired[Any]

    # 7. Tool execution results
    tool_results: Annotated[list[dict[str, Any]], add]

    # 8. Workflow execution management
    current_agent: NotRequired[str]
    workflow_status: NotRequired[str]
    execution_trace: Annotated[list[str], add]
    errors: Annotated[list[str], add]

    # 9. Final response
    final_response: NotRequired[str]
