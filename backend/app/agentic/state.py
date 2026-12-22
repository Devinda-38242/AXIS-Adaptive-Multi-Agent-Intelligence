
from operator import add
from typing import Annotated, TypedDict


class AxisWorkflowState(TypedDict):
    """
    Shared state used by all AXIS agents
    during LangGraph workflow execution.
    """

    # Original user request
    user_request: str

    # Request classification
    task_type: str

    # Execution planning
    execution_plan: list[str]

    # Current workflow information
    current_agent: str
    workflow_status: str

    # Individual agent outputs
    data_understanding_result: str
    data_processing_result: str
    analytics_result: str
    prediction_result: str
    visualization_result: str
    research_result: str
    reporting_result: str

    # Results produced by external tools
    tool_results: Annotated[list[dict], add]

    # Workflow execution history
    execution_trace: Annotated[list[str], add]

    # Error tracking
    errors: Annotated[list[str], add]

    # Final response
    final_response: str
