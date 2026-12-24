
import json
from unittest.mock import AsyncMock, patch

import numpy as np
import pandas as pd
import pytest

from app.agentic.agents.prediction import PredictionAgent


@pytest.fixture
def sample_dataset():
    rng = np.random.default_rng(42)
    rows = 120

    study_hours = rng.uniform(1, 10, rows)
    attendance = rng.uniform(50, 100, rows)
    departments = rng.choice(
        ["IT", "Business", "Engineering"],
        size=rows,
    )
    noise = rng.normal(0, 5, rows)

    exam_score = np.clip(
        35 + (4.5 * study_hours) + (0.25 * attendance) + noise,
        0,
        100,
    )

    pass_fail = np.where(exam_score >= 75, "Pass", "Fail")

    return pd.DataFrame({
        "student_id": range(1, rows + 1),
        "study_hours": study_hours,
        "attendance": attendance,
        "department": departments,
        "exam_score": exam_score,
        "pass_fail": pass_fail,
    })


@pytest.fixture
def dataset_profile():
    return {
        "dataset_overview": {
            "row_count": 120,
            "column_count": 6,
        },
        "constant_columns": [],
        "data_quality": {
            "issue_count": 0,
            "issues": [],
        },
    }


@pytest.fixture
def mock_llm():
    with patch(
        "app.agentic.agents.prediction.get_llm_service"
    ) as mock_service:
        llm = mock_service.return_value
        llm.generate_text = AsyncMock(
            return_value="Prediction explanation."
        )
        yield llm


@pytest.fixture
def agent(mock_llm):
    return PredictionAgent()


@pytest.mark.asyncio
async def test_regression_prediction_success(
    agent,
    sample_dataset,
):
    result = await agent.predict_dataset(
        df=sample_dataset,
        target_column="exam_score",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
        task_type="regression",
        model_name="random_forest_regressor",
    )

    assert result["model"] is not None
    assert result["prediction_results"]["task_type"] == "regression"
    assert result["explanation"] == "Prediction explanation."
    assert result["explanation_status"] == "success"
    assert result["explanation_error"] is None


@pytest.mark.asyncio
async def test_classification_prediction_success(
    agent,
    sample_dataset,
):
    result = await agent.predict_dataset(
        df=sample_dataset,
        target_column="pass_fail",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
        task_type="classification",
    )

    assert result["model"] is not None
    assert result["prediction_results"]["task_type"] == "classification"
    assert result["explanation_status"] == "success"


@pytest.mark.asyncio
async def test_trained_model_is_separate_from_results(
    agent,
    sample_dataset,
):
    result = await agent.predict_dataset(
        df=sample_dataset,
        target_column="exam_score",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
        task_type="regression",
    )

    assert "model" not in result["prediction_results"]
    assert result["model"] is not None

    json.dumps(result["prediction_results"], allow_nan=False)


@pytest.mark.asyncio
async def test_gemini_explanation_failure_preserves_training(
    mock_llm,
    sample_dataset,
):
    mock_llm.generate_text.side_effect = RuntimeError(
        "Temporary service failure"
    )

    agent = PredictionAgent()

    result = await agent.predict_dataset(
        df=sample_dataset,
        target_column="exam_score",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
        task_type="regression",
    )

    assert result["model"] is not None
    assert result["prediction_results"]["task_type"] == "regression"
    assert result["explanation"] is None
    assert result["explanation_status"] == "unavailable"
    assert result["explanation_error"] is not None


@pytest.mark.asyncio
async def test_dataset_profile_is_included_in_prompt(
    agent,
    mock_llm,
    sample_dataset,
    dataset_profile,
):
    await agent.predict_dataset(
        df=sample_dataset,
        target_column="exam_score",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
        task_type="regression",
        dataset_profile=dataset_profile,
    )

    prompt = mock_llm.generate_text.await_args.args[0]

    assert "DATASET PROFILE" in prompt
    assert "row_count" in prompt
    assert "120" in prompt


@pytest.mark.asyncio
async def test_unsupported_task_type_is_rejected(
    agent,
    sample_dataset,
):
    with pytest.raises(ValueError, match="task_type"):
        await agent.predict_dataset(
            df=sample_dataset,
            target_column="exam_score",
            feature_columns=["study_hours"],
            task_type="clustering",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_df",
    [
        None,
        "not a dataframe",
        pd.DataFrame(),
    ],
)
async def test_invalid_dataset_is_rejected(
    agent,
    invalid_df,
):
    with pytest.raises((TypeError, ValueError)):
        await agent.predict_dataset(
            df=invalid_df,
            target_column="exam_score",
            feature_columns=["study_hours"],
            task_type="regression",
        )


def test_new_data_predictions(
    agent,
    sample_dataset,
):
    trained_model_result = train_test_model(
        sample_dataset
    )

    new_data = pd.DataFrame({
        "study_hours": [5.0, 8.0],
        "attendance": [80.0, 95.0],
        "department": ["IT", "Business"],
    })

    predictions = agent.predict_new_data(
        trained_model=trained_model_result,
        new_data=new_data,
    )

    assert len(predictions) == 2


def train_test_model(df):
    from app.agentic.tools.prediction_tools import (
        train_regression_model,
    )

    return train_regression_model(
        df=df,
        target_column="exam_score",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
    )["model"]


@pytest.mark.asyncio
async def test_original_dataset_is_preserved(
    agent,
    sample_dataset,
):
    original_df = sample_dataset.copy(deep=True)

    await agent.predict_dataset(
        df=sample_dataset,
        target_column="exam_score",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
        task_type="regression",
    )

    pd.testing.assert_frame_equal(
        sample_dataset,
        original_df,
    )
