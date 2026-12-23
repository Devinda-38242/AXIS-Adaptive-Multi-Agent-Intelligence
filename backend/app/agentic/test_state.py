
import pandas as pd

from app.agentic.state import AxisWorkflowState


def test_axis_workflow_state():
    state: AxisWorkflowState = {
        "user_request": "Analyse my dataset",
        "task_type": "data_analysis",
        "execution_plan": ["understand_data", "analyse_data"],
        "current_agent": "orchestrator",
        "workflow_status": "initialized",
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
    }

    assert state["user_request"] == "Analyse my dataset"
    assert state["task_type"] == "data_analysis"
    assert state["workflow_status"] == "initialized"


def test_dataset_state():
    df = pd.DataFrame({
        "age": [20, 25, 30],
        "salary": [30000, 40000, 50000],
    })

    state: AxisWorkflowState = {
        "user_request": "Analyse my dataset",
        "original_df": df,
        "processed_df": df.copy(),
        "dataset_reference": "dataset_001",
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
    }

    assert isinstance(state["original_df"], pd.DataFrame)
    assert len(state["original_df"]) == 3
    assert state["dataset_reference"] == "dataset_001"


def test_agent_configuration_state():
    state: AxisWorkflowState = {
        "user_request": "Predict salary",
        "prediction_config": {
            "target_column": "salary",
            "task_type": "regression",
        },
        "chart_requests": [
            {"chart_type": "histogram", "column": "age"}
        ],
        "analysis_options": {"correlation_method": "pearson"},
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
    }

    assert state["prediction_config"]["task_type"] == "regression"
    assert len(state["chart_requests"]) == 1
    assert state["analysis_options"]["correlation_method"] == "pearson"


def test_structured_agent_results():
    state: AxisWorkflowState = {
        "user_request": "Analyse dataset",
        "analytics_result": {
            "analysis_results": {"row_count": 100},
            "explanation_status": "success",
        },
        "prediction_result": {
            "prediction_results": {"accuracy": 0.95}
        },
        "trained_model": object(),
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
    }

    assert state["analytics_result"]["analysis_results"]["row_count"] == 100
    assert state["prediction_result"]["prediction_results"]["accuracy"] == 0.95
    assert state["trained_model"] is not None


def test_workflow_tracking_state():
    state: AxisWorkflowState = {
        "user_request": "Analyse dataset",
        "workflow_status": "running",
        "current_agent": "analytics",
        "tool_results": [{"tool": "descriptive_statistics"}],
        "execution_trace": ["orchestrator", "analytics"],
        "errors": [],
    }

    assert state["current_agent"] == "analytics"
    assert len(state["execution_trace"]) == 2
    assert len(state["tool_results"]) == 1
