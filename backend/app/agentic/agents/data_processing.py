
from typing import Any

import pandas as pd

from app.agentic.tools.data_processing_tools import (
    inspect_dataset,
    clean_dataset,
)
from app.services.llm import get_llm_service


class DataProcessingAgent:
    """
    Agent responsible for coordinating dataset processing
    and generating an explanation of processing results.
    """

    def __init__(self):
        self.llm = get_llm_service()

    async def process_dataset(
        self,
        df: pd.DataFrame,
        remove_duplicates: bool = True,
        missing_strategy: str = "none",
        dataset_profile: dict[str, Any] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """
        Inspect, clean and explain dataset processing.

        Returns:
            A tuple containing the processed DataFrame
            and a processing report.
        """

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("Dataset is empty.")

        # Step 1: Inspect the original dataset.
        original_inspection = inspect_dataset(df)

        # Step 2: Apply Python-based cleaning operations.
        processed_df, processing_report = clean_dataset(
            df=df,
            remove_duplicates=remove_duplicates,
            missing_strategy=missing_strategy,
        )

        # Step 3: Inspect the processed dataset.
        processed_inspection = inspect_dataset(processed_df)

        # Step 4: Prepare the processing explanation.
        prompt = f"""
You are the Data Processing Agent of AXIS,
an intelligent multi-agent data analysis platform.

Explain the following dataset processing results.

ORIGINAL DATASET PROFILE:
{dataset_profile if dataset_profile is not None else "No structured profile was provided."}

ORIGINAL DATASET INSPECTION:
{original_inspection}

PROCESSING OPERATIONS:
{processing_report}

PROCESSED DATASET INSPECTION:
{processed_inspection}

Provide a clear explanation using these sections:

1. Original Dataset Overview
2. Processing Operations Performed
3. Changes to Dataset Quality
4. Remaining Data Quality Issues
5. Recommendations for Further Analysis

IMPORTANT:
- Only report information supported by the supplied results.
- Do not invent numerical values or processing operations.
- Clearly mention any remaining missing values.
- Do not claim that the dataset is perfect or error-free.
- Do not claim that potential outliers were removed unless the processing report confirms it.
- Keep the explanation understandable and professional.
"""

        # Step 5: Generate the explanation without allowing
        # LLM failures to interrupt the actual cleaning operation.
        try:
            explanation = await self.llm.generate_text(prompt)
        except Exception as error:
            explanation = (
                "Dataset cleaning completed successfully, but the "
                f"AI-generated explanation was unavailable: {error}"
            )

        # Step 6: Combine processing results and explanation.
        processing_report["original_inspection"] = original_inspection
        processing_report["processed_inspection"] = processed_inspection
        processing_report["original_profile"] = dataset_profile
        processing_report["explanation"] = explanation

        return processed_df, processing_report
