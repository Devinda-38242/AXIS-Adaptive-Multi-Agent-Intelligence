
import json
from typing import Any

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
    Coordinates statistical analysis and generates
    explainable analytical insights.
    """

    def __init__(self):
        self.llm = get_llm_service()

    async def analyse_dataset(
        self,
        df: pd.DataFrame,
        correlation_method: str = "pearson",
        group_by: str | None = None,
        metric: str | None = None,
        dataset_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Analyse a dataset using Python statistical tools
        and generate an optional Gemini explanation.

        Dataset statistics are calculated independently
        of Gemini so analytical results remain available
        when the LLM service is unavailable.
        """

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("Dataset is empty.")

        if dataset_profile is not None and not isinstance(
            dataset_profile, dict
        ):
            raise TypeError("Dataset profile must be a dictionary.")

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

        # Step 5: Combine Python-generated results.
        analysis_results = {
            "dataset_overview": {
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": df.columns.tolist(),
            },
            "dataset_profile": dataset_profile,
            "descriptive_statistics": descriptive_results,
            "correlation_analysis": correlation_results,
            "distribution_analysis": distribution_results,
            "group_analysis": group_results,
        }

        # Step 6: Prepare the Gemini explanation prompt.
        prompt = f"""
You are the Analytics Agent of AXIS,
an intelligent multi-agent data analysis platform.

Interpret the following Python-generated analytical results.

ANALYTICAL RESULTS:
{json.dumps(analysis_results, indent=2, default=str, allow_nan=False)}

REPORT STRUCTURE:

1. Dataset Overview
2. Data Quality Context
3. Descriptive Statistical Findings
4. Correlation Findings
5. Distribution Observations
6. Group-Based Findings
7. Key Analytical Insights
8. Recommendations for Further Analysis

IMPORTANT ANALYTICAL REQUIREMENTS:

- Base every numerical statement on the supplied results.
- Never invent statistics, values, or observations.
- Treat unavailable statistics as unavailable, not as zero.
- Distinguish missing values from non-finite numerical values
  whenever the supplied results report them separately.
- Use the dataset profile to understand data quality issues
  and interpret statistical findings in context.
- Identify columns that may represent identifiers, such as
  IDs or record numbers. Do not automatically interpret
  their correlations as meaningful relationships.
- Correlation indicates association, not causation.
  Never claim that one variable causes another based
  only on correlation.
- Explain the limitations of small sample sizes.
- Mention constant columns or undefined correlations
  when the supplied results identify them.
- If group analysis is unavailable, state that clearly.
- Do not make unsupported recommendations.
- Explain findings in understandable language.

If dataset profile information is unavailable, do not
assume that the dataset has no data quality issues.
"""

        # Step 7: Generate an optional AI explanation.
        explanation = None
        explanation_error = None

        try:
            explanation = await self.llm.generate_text(prompt)

        except Exception as exc:
            # Preserve Python-generated results even if
            # Gemini or another external service fails.
            explanation_error = (
                f"AI explanation unavailable ({type(exc).__name__})."
            )

        # Step 8: Return the analytical results.
        return {
            "analysis_results": analysis_results,
            "explanation": explanation,
            "explanation_status": (
                "success" if explanation is not None
                else "unavailable"
            ),
            "explanation_error": explanation_error,
        }
