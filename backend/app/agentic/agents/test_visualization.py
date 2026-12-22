
import asyncio
from unittest.mock import AsyncMock

import pandas as pd
import pytest

import app.agentic.agents.visualization as visualization_module
from app.agentic.agents.visualization import VisualizationAgent


def create_sample_dataset():
    return pd.DataFrame({
        "student_id": range(1, 13),
        "department": [
            "IT", "Business", "IT", "Business",
            "IT", "Business", "IT", "Business",
            "IT", "Business", "IT", "Business",
        ],
        "study_hours": [
            2, 3, 4, 5, 6, 7,
            3, 4, 5, 6, 7, 8,
        ],
        "attendance": [
            65, 70, 75, 80, 85, 90,
            68, 73, 78, 83, 88, 95,
        ],
        "exam_score": [
            55, 60, 65, 70, 75, 80,
            58, 63, 68, 73, 78, 85,
        ],
        "semester": [
            1, 1, 2, 2, 3, 3,
            1, 1, 2, 2, 3, 3,
        ],
    })


def create_chart_requests():
    return [
        {
            "chart_type": "histogram",
            "column": "exam_score",
        },
        {
            "chart_type": "bar",
            "x_column": "department",
        },
        {
            "chart_type": "scatter",
            "x_column": "study_hours",
            "y_column": "exam_score",
        },
        {
            "chart_type": "heatmap",
            "columns": [
                "study_hours",
                "attendance",
                "exam_score",
            ],
        },
        {
            "chart_type": "box",
            "column": "exam_score",
            "group_column": "department",
        },
        {
            "chart_type": "line",
            "x_column": "semester",
            "y_column": "exam_score",
        },
    ]


def create_agent(monkeypatch, llm_response="Test explanation"):
    mock_llm = AsyncMock()
    mock_llm.generate_text.return_value = llm_response

    monkeypatch.setattr(
        visualization_module,
        "get_llm_service",
        lambda: mock_llm,
    )

    agent = VisualizationAgent()

    return agent, mock_llm


def test_all_chart_types(monkeypatch):
    print("\nTesting all supported chart types...")

    agent, mock_llm = create_agent(monkeypatch)
    df = create_sample_dataset()

    result = asyncio.run(
        agent.visualize_dataset(
            df,
            create_chart_requests(),
        )
    )

    assert result["chart_count"] == 6
    assert len(result["charts"]) == 6
    assert result["chart_errors"] == []
    assert result["explanation_status"] == "success"
    assert result["explanation"] == "Test explanation"

    for chart in result["charts"]:
        assert "figure" in chart
        assert "data" in chart["figure"]
        assert "layout" in chart["figure"]

    mock_llm.generate_text.assert_awaited_once()

    print("All six chart types generated successfully.")


def test_partial_chart_failure(monkeypatch):
    print("\nTesting partial chart failure...")

    agent, _ = create_agent(monkeypatch)
    df = create_sample_dataset()

    requests = [
        {
            "chart_type": "histogram",
            "column": "exam_score",
        },
        {
            "chart_type": "unsupported_chart",
        },
        {
            "chart_type": "scatter",
            "x_column": "invalid_column",
            "y_column": "exam_score",
        },
    ]

    result = asyncio.run(
        agent.visualize_dataset(df, requests)
    )

    assert result["chart_count"] == 1
    assert len(result["chart_errors"]) == 2
    assert result["charts"][0]["chart_type"] == "histogram"

    print("Valid charts were retained despite invalid requests.")


def test_all_invalid_requests(monkeypatch):
    print("\nTesting completely invalid chart requests...")

    agent, mock_llm = create_agent(monkeypatch)
    df = create_sample_dataset()

    requests = [
        {"chart_type": "unknown"},
        {"chart_type": "histogram", "column": "missing"},
    ]

    result = asyncio.run(
        agent.visualize_dataset(df, requests)
    )

    assert result["chart_count"] == 0
    assert result["charts"] == []
    assert len(result["chart_errors"]) == 2
    assert result["explanation_status"] == "unavailable"

    mock_llm.generate_text.assert_not_awaited()

    print("Invalid requests handled correctly.")


def test_gemini_failure_preserves_charts(monkeypatch):
    print("\nTesting Gemini failure handling...")

    agent, mock_llm = create_agent(monkeypatch)
    mock_llm.generate_text.side_effect = RuntimeError(
        "Gemini temporarily unavailable."
    )

    df = create_sample_dataset()

    result = asyncio.run(
        agent.visualize_dataset(
            df,
            [
                {
                    "chart_type": "histogram",
                    "column": "exam_score",
                }
            ],
        )
    )

    assert result["chart_count"] == 1
    assert result["explanation"] is None
    assert result["explanation_status"] == "unavailable"
    assert "Gemini temporarily unavailable" in result["explanation_error"]

    print("Charts preserved when Gemini is unavailable.")


def test_original_dataset_preserved(monkeypatch):
    print("\nTesting original dataset preservation...")

    agent, _ = create_agent(monkeypatch)
    df = create_sample_dataset()
    original_df = df.copy(deep=True)

    asyncio.run(
        agent.visualize_dataset(
            df,
            create_chart_requests(),
        )
    )

    pd.testing.assert_frame_equal(df, original_df)

    print("Original dataset remains unchanged.")


def test_empty_dataset_validation(monkeypatch):
    print("\nTesting empty dataset validation...")

    agent, _ = create_agent(monkeypatch)

    with pytest.raises(ValueError):
        asyncio.run(
            agent.visualize_dataset(
                pd.DataFrame(),
                create_chart_requests(),
            )
        )

    print("Empty dataset validation passed.")


def test_empty_chart_requests_validation(monkeypatch):
    print("\nTesting empty chart request validation...")

    agent, _ = create_agent(monkeypatch)

    with pytest.raises(ValueError):
        asyncio.run(
            agent.visualize_dataset(
                create_sample_dataset(),
                [],
            )
        )

    print("Empty chart request validation passed.")


def test_invalid_chart_request_type(monkeypatch):
    print("\nTesting invalid chart request type...")

    agent, _ = create_agent(monkeypatch)

    result = asyncio.run(
        agent.visualize_dataset(
            create_sample_dataset(),
            [
                "invalid request",
                {
                    "chart_type": "histogram",
                    "column": "exam_score",
                },
            ],
        )
    )

    assert result["chart_count"] == 1
    assert len(result["chart_errors"]) == 1

    print("Invalid chart request types handled correctly.")


if __name__ == "__main__":
    print("=" * 60)
    print("AXIS VISUALIZATION AGENT TEST")
    print("=" * 60)

    pytest.main([__file__, "-v", "-s"])
