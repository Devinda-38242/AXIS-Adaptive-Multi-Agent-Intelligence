
import asyncio

import numpy as np
import pandas as pd

from app.agentic.agents.prediction import PredictionAgent


def create_sample_dataset() -> pd.DataFrame:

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
        35
        + (4.5 * study_hours)
        + (0.25 * attendance)
        + noise,
        0,
        100,
    )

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


async def main():

    print("=" * 60)
    print("AXIS PREDICTION AGENT TEST")
    print("=" * 60)

    df = create_sample_dataset()
    original_df = df.copy(deep=True)

    agent = PredictionAgent()

    # ----------------------------------------
    # TEST 1: REGRESSION
    # ----------------------------------------

    print("\n--- TEST 1: REGRESSION AGENT ---")

    regression_result = await agent.predict_dataset(
        df=df,
        target_column="exam_score",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
        task_type="regression",
        model_name="random_forest_regressor",
    )

    print(
        "Regression explanation status:",
        regression_result["explanation_status"],
    )

    print(
        "Regression metrics:",
        regression_result["prediction_results"]["metrics"],
    )

    if regression_result["explanation"]:
        print("\nRegression explanation:")
        print(regression_result["explanation"])
    else:
        print(
            "\nRegression explanation unavailable:",
            regression_result["explanation_error"],
        )

    assert regression_result["model"] is not None
    assert regression_result["prediction_results"]["task_type"] == "regression"

    # ----------------------------------------
    # TEST 2: CLASSIFICATION
    # ----------------------------------------

    print("\n--- TEST 2: CLASSIFICATION AGENT ---")

    classification_result = await agent.predict_dataset(
        df=df,
        target_column="pass_fail",
        feature_columns=[
            "study_hours",
            "attendance",
            "department",
        ],
        task_type="classification",
        model_name="logistic_regression",
    )

    print(
        "Classification explanation status:",
        classification_result["explanation_status"],
    )

    print(
        "Classification metrics:",
        classification_result["prediction_results"]["metrics"],
    )

    if classification_result["explanation"]:
        print("\nClassification explanation:")
        print(classification_result["explanation"])
    else:
        print(
            "\nClassification explanation unavailable:",
            classification_result["explanation_error"],
        )

    assert classification_result["model"] is not None
    assert (
        classification_result["prediction_results"]["task_type"]
        == "classification"
    )

    # ----------------------------------------
    # TEST 3: NEW PREDICTIONS
    # ----------------------------------------

    print("\n--- TEST 3: NEW DATA PREDICTIONS ---")

    new_students = pd.DataFrame({
        "study_hours": [5.0, 8.0],
        "attendance": [80.0, 95.0],
        "department": ["IT", "Business"],
    })

    new_predictions = agent.predict_new_data(
        trained_model=regression_result["model"],
        new_data=new_students,
    )

    print("New predicted exam scores:", new_predictions)

    assert len(new_predictions) == 2

    # ----------------------------------------
    # TEST 4: ORIGINAL DATASET VERIFICATION
    # ----------------------------------------

    print("\n--- TEST 4: DATASET PRESERVATION ---")

    pd.testing.assert_frame_equal(
        df,
        original_df,
    )

    print("Original dataset remains unchanged.")

    print("\n" + "=" * 60)
    print("PREDICTION AGENT TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
