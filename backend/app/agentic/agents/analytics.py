
import json
import pandas as pd

from app.agentic.tools.analytics_tools import (
    descriptive_statistics,
    correlation_analysis,
    distribution_analysis,
    group_analysis,
)

from app.services.llm import get_llm_service


class AnalyticsAgent:
    """
    Responsible for coordinating statistical analysis
    and generating explainable analytical insights.
    """

    def __init__(self):
        self.llm = get_llm_service()

    async def analyse_dataset(
        self,
        df: pd.DataFrame,
        correlation_method: str = "pearson",
        group_by: str | None = None,
        metric: str | None = None,
    ) -> dict:
        """
        Analyse a dataset using Python tools and Gemini.

        Returns:
            A dictionary containing analytical results,
            Gemini explanation and explanation status.
        """

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("Dataset is empty.")

        # Step 1: Calculate descriptive statistics.
        descriptive_results = descriptive_statistics(df)

        # Step 2: Perform correlation analysis.
        correlation_results = correlation_analysis(
            df,
            method=correlation_method,
        )

        # Step 3: Analyse data distributions.
        distribution_results = distribution_analysis(df)

        # Step 4: Perform optional group-based analysis.
        group_results = None

        if group_by is not None:
            group_results = group_analysis(
                df,
                group_by=group_by,
                metric=metric,
            )

        # Combine all Python-generated analytical results.
        analysis_results = {
            "dataset_overview": {
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": df.columns.tolist(),
            },
            "descriptive_statistics": descriptive_results,
            "correlation_analysis": correlation_results,
            "distribution_analysis": distribution_results,
            "group_analysis": group_results,
        }

        # Step 5: Prepare the Gemini explanation prompt.
        prompt = f"""
You are the Analytics Agent of AXIS,
an intelligent multi-agent data analysis platform.

Interpret the following Python-generated analytical results.

ANALYTICAL RESULTS:
{json.dumps(analysis_results, indent=2, default=str)}

Provide a professional analytical report using these sections:

1. Dataset Overview
2. Descriptive Statistical Findings
3. Correlation Findings
4. Distribution Observations
5. Group-Based Findings
6. Key Analytical Insights
7. Recommendations for Further Analysis

IMPORTANT REQUIREMENTS:

- Base every numerical statement on the supplied results.
- Do not invent statistics or observations.
- Correlation does not establish causation.
- Identify potentially misleading correlations involving
  identifier columns when they are present.
- Mention limitations caused by small sample sizes.
- If group analysis is unavailable, state that clearly.
- Explain findings in understandable language.
"""

        # Step 6: Ask Gemini to interpret the results.
        explanation = None
        explanation_error = None

        try:
            explanation = await self.llm.generate_text(prompt)

        except (RuntimeError, ValueError) as exc:
            explanation_error = str(exc)

        # Step 7: Return analytical results even if
        # Gemini explanation generation fails.
        return {
            "analysis_results": analysis_results,
            "explanation": explanation,
            "explanation_status": (
                "success" if explanation is not None
                else "unavailable"
            ),
            "explanation_error": explanation_error,
        }
