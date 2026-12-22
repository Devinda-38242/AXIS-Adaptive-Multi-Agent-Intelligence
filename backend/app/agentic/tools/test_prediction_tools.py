
import numpy as np
import pandas as pd
import pytest

from app.agentic.tools.prediction_tools import (
    validate_prediction_data,
    train_regression_model,
    train_classification_model,
    evaluate_regression_model,
    evaluate_classification_model,
    predict_values,
)


@pytest.fixture
def df() -> pd.DataFrame:
    """Create a reproducible dataset for prediction testing."""

    rng = np.random.default_rng(42)

    rows = 120

    study_hours = rng.uniform(1, 10, rows)
    attendance = rng.uniform(50, 100, rows)

    departments = rng.choice(
        ["IT", "Business", "Engineering"],
        size=rows,
    )

    noise = rng.normal(0, 5, rows)

    exam_score = (
        35
        + (4.5 * study_hours)
        + (0.25 * attendance)
        + noise
    )

    exam_score = np.clip(exam_score, 0, 100)

    pass_fail = np.where(
        exam_score >= 75,
        "Pass",
        "Fail",
    )

    return pd.DataFrame({
        "student_id": range(1, rows + 1),
        "study_hours": study_hours,
        "attendance": attendance,
        "department": departments,
        "exam_score": exam_score,
        "pass_fail": pass_fail,
    })


@pytest.fixture
def regression_result(df):
    """Train a regression model for prediction tests."""

    return train_regression_model(
        df=df,
        target_column="exam_score",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
        model_name="random_forest_regressor",
        test_size=0.2,
    )


def test_validation(df):
    result = validate_prediction_data(
        df=df,
        target_column="exam_score",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
        task_type="regression",
    )

    assert result["feature_count"] == 3
    assert result["usable_rows"] == 120


def test_regression(df):
    result = train_regression_model(
        df=df,
        target_column="exam_score",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
        model_name="random_forest_regressor",
        test_size=0.2,
    )

    assert result["task_type"] == "regression"
    assert result["training_samples"] == 96
    assert result["testing_samples"] == 24

    assert "mae" in result["metrics"]
    assert "rmse" in result["metrics"]
    assert "r2" in result["metrics"]


def test_classification(df):
    result = train_classification_model(
        df=df,
        target_column="pass_fail",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
        model_name="logistic_regression",
        test_size=0.2,
    )

    assert result["task_type"] == "classification"
    assert result["training_samples"] == 96
    assert result["testing_samples"] == 24

    assert "accuracy" in result["metrics"]
    assert "precision_macro" in result["metrics"]
    assert "recall_macro" in result["metrics"]
    assert "f1_macro" in result["metrics"]
    assert "confusion_matrix" in result["metrics"]


def test_prediction_generation(regression_result):
    new_students = pd.DataFrame({
        "study_hours": [5.0, 8.0],
        "attendance": [80.0, 95.0],
        "department": ["IT", "Business"],
    })

    predictions = predict_values(
        model=regression_result["model"],
        input_data=new_students,
    )

    assert len(predictions) == 2


def test_evaluation_functions():
    regression_metrics = evaluate_regression_model(
        y_true=[70, 80, 90],
        y_pred=[72, 78, 91],
    )

    classification_metrics = evaluate_classification_model(
        y_true=["Pass", "Fail", "Pass", "Fail"],
        y_pred=["Pass", "Fail", "Fail", "Fail"],
    )

    assert regression_metrics["mae"] >= 0
    assert 0 <= classification_metrics["accuracy"] <= 1


def test_validation_errors(df):
    with pytest.raises(ValueError):
        validate_prediction_data(
            df=df,
            target_column="exam_score",
            feature_columns=[
                "study_hours",
                "exam_score",
            ],
            task_type="regression",
        )

    with pytest.raises(ValueError):
        train_regression_model(
            df=df.head(5),
            target_column="exam_score",
            feature_columns=["study_hours"],
        )


def test_original_dataset_preservation(df):
    original_df = df.copy(deep=True)

    train_regression_model(
        df=df,
        target_column="exam_score",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
    )

    pd.testing.assert_frame_equal(df, original_df)
