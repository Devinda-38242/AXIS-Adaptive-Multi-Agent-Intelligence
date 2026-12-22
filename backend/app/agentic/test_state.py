
from app.agentic.state import AxisWorkflowState


def test_axis_workflow_state():
    state: AxisWorkflowState = {
        "user_request": "Analyse my dataset",
        "task_type": "data_analysis",
        "execution_plan": ["understand_data", "analyse_data"],
        "current_agent": "orchestrator",
        "workflow_status": "initialized",
        "data_understanding_result": "",
        "data_processing_result": "",
        "analytics_result": "",
        "prediction_result": "",
        "visualization_result": "",
        "research_result": "",
        "reporting_result": "",
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
        "final_response": "",
    }

    assert state["user_request"] == "Analyse my dataset"
    assert state["workflow_status"] == "initialized"

    print("AXIS shared workflow state is working!")


if __name__ == "__main__":
    test_axis_workflow_state()
