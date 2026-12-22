
import json

import pandas as pd

from app.agentic.tools.visualization_tools import (
    create_histogram,
    create_bar_chart,
    create_scatter_plot,
    create_correlation_heatmap,
    create_box_plot,
    create_line_chart,
)
from app.services.llm import get_llm_service


class VisualizationAgent:
    """
    Coordinates Python-based chart generation
    and Gemini-powered visualization explanations.

    Python and Plotly generate all chart data.
    Gemini only interprets the generated results.
    """

    def __init__(self):
        self.llm = get_llm_service()

    async def visualize_dataset(
        self,
        df: pd.DataFrame,
        chart_requests: list[dict],
    ) -> dict:
        """
        Generate requested visualizations from a dataset.

        Each chart request contains:
            chart_type: The requested chart type.
            Additional parameters required by that chart.

        Returns:
            Generated charts, errors and Gemini explanation.
        """

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("Cannot visualize an empty dataset.")

        if not isinstance(chart_requests, list) or not chart_requests:
            raise ValueError(
                "At least one chart request must be provided."
            )

        chart_functions = {
            "histogram": create_histogram,
            "bar": create_bar_chart,
            "scatter": create_scatter_plot,
            "heatmap": create_correlation_heatmap,
            "box": create_box_plot,
            "line": create_line_chart,
        }

        generated_charts = []
        chart_errors = []

        for index, request in enumerate(chart_requests):

            if not isinstance(request, dict):
                chart_errors.append({
                    "chart_index": index,
                    "error": "Chart request must be a dictionary.",
                })
                continue

            chart_type = request.get("chart_type")

            if chart_type not in chart_functions:
                chart_errors.append({
                    "chart_index": index,
                    "chart_type": chart_type,
                    "error": f"Unsupported chart type: {chart_type}",
                })
                continue

            parameters = {
                key: value
                for key, value in request.items()
                if key != "chart_type"
            }

            try:
                chart_result = chart_functions[chart_type](
                    df,
                    **parameters,
                )

                generated_charts.append({
                    "chart_index": index,
                    **chart_result,
                })

            except (ValueError, TypeError, KeyError) as exc:
                chart_errors.append({
                    "chart_index": index,
                    "chart_type": chart_type,
                    "error": str(exc),
                })

        if not generated_charts:
            return {
                "charts": [],
                "chart_count": 0,
                "chart_errors": chart_errors,
                "explanation": None,
                "explanation_status": "unavailable",
                "explanation_error": (
                    "No charts could be generated successfully."
                ),
            }

        chart_summaries = []

        for chart in generated_charts:
            figure = chart["figure"]

            chart_summaries.append({
                "chart_index": chart["chart_index"],
                "chart_type": chart["chart_type"],
                "title": chart["title"],
                "trace_count": len(figure.get("data", [])),
                "trace_types": [
                    trace.get("type")
                    for trace in figure.get("data", [])
                ],
            })

        prompt = f"""
You are AXIS, an explainable multi-agent
data analysis platform.

Your task is to interpret visualizations generated
by Python using Plotly.

## Dataset Overview

Rows: {len(df)}
Columns: {len(df.columns)}
Column names: {list(df.columns)}

## Generated Visualization Information

{json.dumps(chart_summaries, indent=2)}

## Chart Generation Errors

{json.dumps(chart_errors, indent=2)}

## Instructions

Produce a structured visualization interpretation report.

Include the following sections:

1. Visualization Overview
   - Explain the purpose of the generated charts.

2. Chart-by-Chart Interpretation
   - Explain what each chart is designed to communicate.
   - Identify the variables represented.
   - Explain what patterns the chart can help users investigate.
   - Do not claim specific trends or numerical findings unless
     they are explicitly supported by the supplied information.

3. Analytical Considerations
   - Explain how the user should interpret the charts.
   - Mention relevant limitations such as sample size,
     missing values and variable selection when appropriate.

4. Recommendations
   - Suggest useful follow-up analyses.
   - Recommend additional charts only when relevant.

5. Visualization Limitations
   - Mention any chart generation errors.
   - Explain that a chart alone does not establish causation.

Important rules:

- Python generated all chart configurations.
- Do not invent numerical values, statistical findings,
  correlations or trends.
- Do not claim to have visually inspected chart images.
- Do not assume that a variable represents a specific
  real-world concept beyond its supplied column name.
- Distinguish chart purpose from actual findings.
- Be clear, accurate and academically appropriate.
"""

        explanation = None
        explanation_error = None

        try:
            explanation = await self.llm.generate_text(prompt)

        except (RuntimeError, ValueError) as exc:
            explanation_error = str(exc)

        return {
            "charts": generated_charts,
            "chart_count": len(generated_charts),
            "chart_errors": chart_errors,
            "explanation": explanation,
            "explanation_status": (
                "success" if explanation is not None
                else "unavailable"
            ),
            "explanation_error": explanation_error,
        }
