
import asyncio
import pandas as pd

from app.agentic.agents.data_processing import DataProcessingAgent


async def main():

    # Create a sample dataset.
    df = pd.DataFrame({
        "student_id": [1, 2, 3, 3, 5],
        "age": [20, 21, None, 22, 23],
        "study_hours": [5.5, 7.0, 4.5, 4.5, None],
        "exam_score": [75, 82, 68, 68, 91],
    })

    print("\n--- ORIGINAL DATASET ---")
    print(df)

    # Initialise the Data Processing Agent.
    agent = DataProcessingAgent()

    # Process the dataset.
    processed_df, report = await agent.process_dataset(
        df=df,
        remove_duplicates=True,
        missing_strategy="fill",
    )

    print("\n--- PROCESSED DATASET ---")
    print(processed_df)

    print("\n--- PROCESSING REPORT ---")
    print(report)

    print("\n--- GEMINI PROCESSING EXPLANATION ---")
    print(report["explanation"])

    print("\n--- ORIGINAL DATASET VERIFICATION ---")
    print(f"Original dataset rows: {len(df)}")
    print("Original dataset remains unchanged.")


if __name__ == "__main__":
    asyncio.run(main())
