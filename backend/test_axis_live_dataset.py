
import asyncio
import pandas as pd

from app.agentic.graph import build_axis_graph


async def main():
    print("Loading sample dataset...")

    df = pd.read_csv("data/sample_student_performance.csv")

    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Missing values:\n{df.isnull().sum()}")

    graph = build_axis_graph()

    initial_state = {
        "user_request": (
            "Analyse this student performance dataset. "
            "Understand its structure, clean missing values, "
            "perform statistical analysis, build a prediction "
            "model for exam_score, and generate useful charts. "
            "Finally, prepare a comprehensive report."
        ),
        "original_df": df,
        "processing_options": {
            "remove_duplicates": True,
            "missing_strategy": "fill",
        },
        "analysis_options": {},
        "prediction_config": {
            "target_column": "exam_score",
            "feature_columns": [
                "study_hours",
                "attendance",
                "assignment_score",
                "department",
            ],
            "task_type": "regression",
        },
        "chart_requests": [
            {
                "chart_type": "histogram",
                "column": "exam_score",
            },
            {
                "chart_type": "scatter",
                "x_column": "study_hours",
                "y_column": "exam_score",
            },
            {
                "chart_type": "bar",
                "x_column": "department",
            },
        ],
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
    }

    print("\nStarting AXIS live dataset workflow...\n")

    result = await graph.ainvoke(initial_state)

    print("\n========== AXIS LIVE DATASET RESULTS ==========")
    print("Execution plan:", result.get("execution_plan"))
    print("Execution trace:", result.get("execution_trace"))
    print("Workflow status:", result.get("workflow_status"))
    print("Errors:", result.get("errors"))
    print("\nFinal response:\n")
    print(result.get("final_response"))


if __name__ == "__main__":
    asyncio.run(main())
