
from app.services.llm import get_llm_service


class DataUnderstandingAgent:
    """
    AXIS Data Understanding Agent.

    Responsible for interpreting dataset metadata
    and identifying potential data-quality issues.
    """

    def __init__(self):
        self.llm = get_llm_service()

    async def analyse_dataset(self, dataset_summary: str) -> str:
        """
        Analyse a dataset using its supplied summary.
        """

        if not dataset_summary.strip():
            raise ValueError("Dataset summary cannot be empty.")

        prompt = f"""
        You are the Data Understanding Agent of AXIS,
        an intelligent multi-agent data science platform.

        Your responsibility is to understand datasets
        and provide accurate, structured observations.

        Analyse the following dataset information:

        {dataset_summary}

        Provide your analysis using these sections:

        1. Dataset Overview
        2. Column Understanding
        3. Data Types
        4. Data Quality Observations
        5. Potential Analysis Opportunities
        6. Recommendations for the Data Processing Agent

        Important instructions:
        - Only use the information provided.
        - Do not invent dataset statistics.
        - Clearly identify information that is unavailable.
        - Provide clear and technically accurate observations.
        - Do not modify the original dataset.

        """

        return await self.llm.generate_text(prompt)
