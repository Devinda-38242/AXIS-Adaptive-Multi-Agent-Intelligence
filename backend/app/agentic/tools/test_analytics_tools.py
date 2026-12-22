
import pandas as pd

from app.agentic.tools.analytics_tools import (
    descriptive_statistics,
    correlation_analysis,
    distribution_analysis,
    group_analysis,
)


def main():

    df = pd.DataFrame({
        "student_id": [1, 2, 3, 4, 5, 6],
        "department": [
            "IT", "IT", "Business",
            "Business", "IT", "Business"
        ],
        "study_hours": [3.0, 5.0, 4.0, 7.0, 6.0, 8.0],
        "attendance": [70, 80, 75, 90, 85, 95],
        "exam_score": [60, 70, 65, 85, 78, 92],
    })

    print("\n--- SAMPLE DATASET ---")
    print(df)

    print("\n--- DESCRIPTIVE STATISTICS ---")
    print(descriptive_statistics(df))

    print("\n--- CORRELATION ANALYSIS ---")
    print(correlation_analysis(df, method="pearson"))

    print("\n--- DISTRIBUTION ANALYSIS ---")
    print(distribution_analysis(df))

    print("\n--- GROUP ANALYSIS ---")
    print(
        group_analysis(
            df,
            group_by="department",
            metric="exam_score",
        )
    )


if __name__ == "__main__":
    main()
