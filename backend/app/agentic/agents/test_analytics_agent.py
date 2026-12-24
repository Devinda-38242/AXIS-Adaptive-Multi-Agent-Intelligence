from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from app.agentic.agents.analytics import AnalyticsAgent


@pytest.fixture
def sample_dataset():
    return pd.DataFrame({
        "department": ["IT", "IT", "HR", "HR", "Finance"],
        "hours": [5, 7, 4, 6, 8],
        "score": [70, 85, 65, 80, 90],
    })


@pytest.fixture
def mock_llm():
    with patch("app.agentic.agents.analytics.get_llm_service") as mock_factory:
        service = MagicMock()
        service.generate_text = AsyncMock(
            return_value="The dataset shows several analytical patterns."
        )
        mock_factory.return_value = service
        yield service


@pytest.mark.asyncio
async def test_analytics_agent_returns_complete_results(
    sample_dataset,
    mock_llm,
):
    agent = AnalyticsAgent()

    result = await agent.analyse_dataset(
        df=sample_dataset,
        correlation_method="spearman",
        group_by="department",
        metric="score",
    )

    analysis = result["analysis_results"]

    assert analysis["dataset_overview"]["rows"] == 5
    assert analysis["dataset_overview"]["columns"] == 3

    assert "numeric_statistics" in analysis["descriptive_statistics"]
    assert "correlation_matrix" in analysis["correlation_analysis"]
    assert analysis["correlation_analysis"]["method"] == "spearman"

    assert "numeric_distributions" in analysis["distribution_analysis"]
    assert analysis["group_analysis"]["group_by"] == "department"

    assert result["explanation"] is not None
    assert result["explanation_status"] == "success"
    assert result["explanation_error"] is None

    mock_llm.generate_text.assert_awaited_once()


@pytest.mark.asyncio
async def test_analytics_agent_without_group_analysis(
    sample_dataset,
    mock_llm,
):
    agent = AnalyticsAgent()

    result = await agent.analyse_dataset(df=sample_dataset)

    assert result["analysis_results"]["group_analysis"] is None


@pytest.mark.asyncio
async def test_analytics_agent_includes_dataset_profile(
    sample_dataset,
    mock_llm,
):
    agent = AnalyticsAgent()

    dataset_profile = {
        "dataset_overview": {
            "row_count": 5,
            "column_count": 3,
        },
        "data_quality": {
            "issue_count": 1,
        },
    }

    result = await agent.analyse_dataset(
        df=sample_dataset,
        dataset_profile=dataset_profile,
    )

    assert (
        result["analysis_results"]["dataset_profile"]
        == dataset_profile
    )

    prompt = mock_llm.generate_text.call_args.args[0]
    assert "dataset_profile" in prompt
    assert "issue_count" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("Service unavailable"),
        ValueError("Invalid response"),
        Exception("Unexpected API error"),
    ],
)
async def test_analytics_agent_handles_gemini_errors(
    sample_dataset,
    mock_llm,
    error,
):
    mock_llm.generate_text.side_effect = error

    agent = AnalyticsAgent()

    result = await agent.analyse_dataset(df=sample_dataset)

    assert result["analysis_results"] is not None
    assert result["explanation"] is None
    assert result["explanation_status"] == "unavailable"
    assert result["explanation_error"] is not None


@pytest.mark.asyncio
async def test_analytics_agent_rejects_invalid_input(mock_llm):
    agent = AnalyticsAgent()

    with pytest.raises(TypeError):
        await agent.analyse_dataset(df={"score": [70, 80]})


@pytest.mark.asyncio
async def test_analytics_agent_rejects_empty_dataset(mock_llm):
    agent = AnalyticsAgent()

    with pytest.raises(ValueError, match="Dataset is empty"):
        await agent.analyse_dataset(df=pd.DataFrame())


@pytest.mark.asyncio
async def test_analytics_agent_does_not_modify_dataset(
    sample_dataset,
    mock_llm,
):
    original_dataset = sample_dataset.copy(deep=True)

    agent = AnalyticsAgent()

    await agent.analyse_dataset(df=sample_dataset)

    pd.testing.assert_frame_equal(sample_dataset, original_dataset)