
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

    # 2. Dataset information
    original_df: NotRequired[Any]
    processed_df: NotRequired[Any]
    dataset_reference: NotRequired[str]

    # 3. Agent configurations
    analysis_options: NotRequired[dict[str, Any]]
    prediction_config: NotRequired[dict[str, Any]]
    chart_requests: NotRequired[list[dict[str, Any]]]
    research_query: NotRequired[str]
    processing_options: NotRequired[dict[str, Any]]
    analysis_options: NotRequired[dict[str, Any]]
    prediction_config: NotRequired[dict[str, Any]]
    chart_requests: NotRequired[list[dict[str, Any]]]
    research_query: NotRequired[str]
    research_options: NotRequired[dict[str, Any]]

    # 4. Specialised agent results
    data_understanding_result: NotRequired[Any]
    data_processing_result: NotRequired[Any]
    analytics_result: NotRequired[Any]
    prediction_result: NotRequired[Any]
    trained_model: NotRequired[Any]
    visualization_result: NotRequired[Any]
    research_result: NotRequired[Any]
    reporting_result: NotRequired[Any]

    # 5. Tool execution results
    tool_results: Annotated[list[dict[str, Any]], add]

    # 6. Workflow execution management
    current_agent: NotRequired[str]
    workflow_status: NotRequired[str]
    execution_trace: Annotated[list[str], add]
    errors: Annotated[list[str], add]

    # 7. Final response
    final_response: NotRequired[str]
