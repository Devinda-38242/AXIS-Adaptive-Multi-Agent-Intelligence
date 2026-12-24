
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from app.agentic.nodes.analytics_node import analytics_node


@pytest.mark.asyncio
async def test_analytics_node():
    df = pd.DataFrame({
        "age": [20, 25, 30],
        "score": [70, 80, 90],
    })

    dataset_profile = {
        "dataset_overview": {
            "row_count": 3,
            "column_count": 2,
        }
    }

    expected_result = {
        "analysis_results": {"rows": 3},
        "explanation": "The dataset shows a positive trend.",
        "explanation_status": "success",
        "explanation_error": None,
    }

    with patch(
        "app.agentic.nodes.analytics_node.AnalyticsAgent"
    ) as mock_agent:

        mock_agent.return_value.analyse_dataset = AsyncMock(
            return_value=expected_result
        )

        state = {
            "user_request": "Analyse the dataset",
            "original_df": df,
            "dataset_profile": dataset_profile,
            "analysis_options": {
                "correlation_method": "spearman",
                "group_by": "age",
                "metric": "score",
            },
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }

        result = await analytics_node(state)

    assert result["analytics_result"] == expected_result
    assert result["current_agent"] == "analytics"
    assert result["execution_trace"] == ["analytics"]

    mock_agent.return_value.analyse_dataset.assert_awaited_once_with(
        df=df,
        correlation_method="spearman",
        group_by="age",
        metric="score",
        dataset_profile=dataset_profile,
    )


@pytest.mark.asyncio
async def test_analytics_node_uses_processed_dataset():
    original_df = pd.DataFrame({"value": [1, 2]})
    processed_df = pd.DataFrame({"value": [1, 2, 3]})

    with patch(
        "app.agentic.nodes.analytics_node.AnalyticsAgent"
    ) as mock_agent:

        mock_agent.return_value.analyse_dataset = AsyncMock(
            return_value={"analysis_results": {}}
        )

        state = {
            "user_request": "Analyse dataset",
            "original_df": original_df,
            "processed_df": processed_df,
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }

        await analytics_node(state)

        mock_agent.return_value.analyse_dataset.assert_awaited_once_with(
            df=processed_df,
            correlation_method="pearson",
            group_by=None,
            metric=None,
            dataset_profile=None,
        )


@pytest.mark.asyncio
async def test_analytics_node_requires_dataset():
    state = {
        "user_request": "Analyse dataset",
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
    }

    with pytest.raises(
        ValueError,
        match="Analytics requires an available dataset",
    ):
        await analytics_node(state)


@pytest.mark.asyncio
async def test_analytics_node_passes_dataset_profile():
    df = pd.DataFrame({"score": [70, 80, 90]})

    dataset_profile = {
        "data_quality": {
            "issue_count": 2,
        }
    }

    with patch(
        "app.agentic.nodes.analytics_node.AnalyticsAgent"
    ) as mock_agent:

        mock_agent.return_value.analyse_dataset = AsyncMock(
            return_value={"analysis_results": {}}
        )

        await analytics_node({
            "original_df": df,
            "dataset_profile": dataset_profile,
        })

        call_kwargs = (
            mock_agent.return_value.analyse_dataset.call_args.kwargs
        )

        assert call_kwargs["dataset_profile"] == dataset_profile


@pytest.mark.asyncio
async def test_analytics_node_defaults_dataset_profile_to_none():
    df = pd.DataFrame({"score": [70, 80, 90]})

    with patch(
        "app.agentic.nodes.analytics_node.AnalyticsAgent"
    ) as mock_agent:

        mock_agent.return_value.analyse_dataset = AsyncMock(
            return_value={"analysis_results": {}}
        )

        await analytics_node({
            "original_df": df,
        })

        call_kwargs = (
            mock_agent.return_value.analyse_dataset.call_args.kwargs
        )

        assert call_kwargs["dataset_profile"] is None
