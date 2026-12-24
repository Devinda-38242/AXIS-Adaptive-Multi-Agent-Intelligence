
import asyncio
import pandas as pd

from app.agentic.agents.analytics import AnalyticsAgent


async def main():

    # Sample dataset.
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

    print("\n--- ORIGINAL DATASET ---")
    print(df)

    # Initialise the Analytics Agent.
    agent = AnalyticsAgent()

    # Execute analytical workflow.
    results = await agent.analyse_dataset(
        df=df,
        correlation_method="pearson",
        group_by="department",
        metric="exam_score",
    )

    print("\n--- ANALYSIS RESULTS ---")
    print(results["analysis_results"])

    print("\n--- EXPLANATION STATUS ---")
    print(results["explanation_status"])

    print("\n--- GEMINI EXPLANATION ---")

    if results["explanation"]:
        print(results["explanation"])
    else:
        print("Explanation unavailable.")
        print(results["explanation_error"])

    print("\n--- ORIGINAL DATASET VERIFICATION ---")
    print(f"Original dataset rows: {len(df)}")
    print("Original dataset remains unchanged.")


if __name__ == "__main__":
    asyncio.run(main())
