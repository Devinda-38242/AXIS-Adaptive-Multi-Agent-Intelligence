
import asyncio

from app.agentic.agents.data_understanding import (
    DataUnderstandingAgent,
)


async def main():
    agent = DataUnderstandingAgent()

    dataset_summary = """
    Dataset Name: Student Performance

    Total Rows: 1000

    Columns:
    - student_id: Integer
    - age: Integer
    - attendance: Float
    - study_hours: Float
    - exam_score: Float

    Missing Values:
    - attendance: 5
    - study_hours: 12
    - exam_score: 3
    """

    print("Running AXIS Data Understanding Agent...\n")

    result = await agent.analyse_dataset(dataset_summary)

    print("=" * 60)
    print("DATA UNDERSTANDING AGENT RESULT")
    print("=" * 60)
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
