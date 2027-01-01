import json
from unittest.mock import AsyncMock, patch

import pytest

from app.agentic.nodes.response_node import (
    UserResponseGenerationError,
    response_node,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_request", "answer"),
    [
        (
            "Hello AXIS, what can you do?",
            "AXIS can coordinate data analysis, research, predictions, and reporting when the needed data and services are available.",
        ),
        ("Hi there!", "Hello! What would you like to work on today?"),
        (
            "What is a useful retail KPI?",
            "Gross margin shows how much revenue remains after the cost of goods sold.",
        ),
    ],
)
async def test_general_conversation_returns_natural_answer(user_request, answer):
    llm = AsyncMock()
    llm.generate_structured_json.return_value = json.dumps({"answer": answer})

    with patch("app.agentic.nodes.response_node.get_llm_service", return_value=llm):
        result = await response_node({"user_request": user_request})

    assert result["final_response"] == answer
    assert result["current_agent"] == "response"
    assert result["workflow_status"] == "completed"


@pytest.mark.asyncio
async def test_dataset_request_without_data_is_clear_and_does_not_claim_analysis():
    llm = AsyncMock()
    llm.generate_structured_json.return_value = json.dumps(
        {"answer": "I don't have a retail dataset to analyse yet. Share one and I can calculate the KPIs; meanwhile I can outline the analysis."}
    )
    with patch("app.agentic.nodes.response_node.get_llm_service", return_value=llm):
        result = await response_node(
            {
                "user_request": "Analyse the performance of a retail business. Identify important KPIs and five actionable business insights.",
                "dataset_requirement_unmet": True,
            }
        )

    prompt = llm.generate_structured_json.await_args.args[0]
    assert '"dataset_requested_but_unavailable": true' in prompt
    assert "don't have a retail dataset" in result["final_response"].lower()


@pytest.mark.asyncio
async def test_specialist_results_and_research_sources_are_available_for_synthesis():
    llm = AsyncMock()
    llm.generate_structured_json.return_value = json.dumps(
        {"answer": "Gross margin increased in the supplied results. The cited paper is Example Study (2024), https://example.org/paper."}
    )
    state = {
        "user_request": "Summarize the analysis and research.",
        "analytics_result": {"gross_margin_change": 0.08},
        "prediction_result": {"forecast": "provided result"},
        "research_result": {
            "research_summary": "The supplied study reports an association.",
            "sources": [{"title": "Example Study", "publication_year": 2024, "url": "https://example.org/paper"}],
        },
        "reporting_result": {"report_status": "success", "report": "Integrated findings from the supplied agents."},
    }

    with patch("app.agentic.nodes.response_node.get_llm_service", return_value=llm):
        result = await response_node(state)

    prompt = llm.generate_structured_json.await_args.args[0]
    assert "gross_margin_change" in prompt
    assert "Example Study" in prompt
    assert "Integrated findings from the supplied agents." in prompt
    assert result["final_response"].startswith("Gross margin increased")


@pytest.mark.asyncio
async def test_routing_commentary_and_graph_state_never_cross_response_boundary():
    internal_reason = "The user is asking a general question about AXIS's capabilities, which requires only a conversational response."
    llm = AsyncMock()
    llm.generate_structured_json.return_value = json.dumps(
        {"answer": "AXIS coordinates specialist agents to help with supported analysis and research tasks."}
    )
    state = {
        "user_request": "Hello AXIS, what can you do?",
        "reason": internal_reason,
        "execution_plan": ["response"],
        "current_agent": "orchestrator",
        "execution_trace": ["dataset_ingestion", "orchestrator"],
        "errors": ["internal diagnostic that must not reach the user"],
    }

    with patch("app.agentic.nodes.response_node.get_llm_service", return_value=llm):
        result = await response_node(state)

    prompt = llm.generate_structured_json.await_args.args[0]
    assert internal_reason not in prompt
    assert "internal diagnostic" not in prompt
    assert "execution_plan" not in prompt
    assert internal_reason not in result["final_response"]
    assert "internal diagnostic" not in result["final_response"]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ["", "{not-json", '{"answer":"   "}', '{"answer":"ok","debug_state":{}}'])
async def test_empty_or_invalid_structured_response_is_rejected(raw):
    llm = AsyncMock()
    llm.generate_structured_json.return_value = raw
    with (
        patch("app.agentic.nodes.response_node.get_llm_service", return_value=llm),
        pytest.raises(UserResponseGenerationError, match="could not prepare"),
    ):
        await response_node({"user_request": "Hello"})


@pytest.mark.asyncio
async def test_response_generation_failure_raises_safe_error():
    llm = AsyncMock()
    llm.generate_structured_json.side_effect = RuntimeError("private provider diagnostic")
    with (
        patch("app.agentic.nodes.response_node.get_llm_service", return_value=llm),
        pytest.raises(UserResponseGenerationError) as raised,
    ):
        await response_node({"user_request": "Hello"})
    assert "private provider diagnostic" not in str(raised.value)


@pytest.mark.asyncio
async def test_conversation_history_and_memory_are_supplied_as_context():
    llm = AsyncMock()
    llm.generate_structured_json.return_value = json.dumps({"answer": "Yes, I can continue with your earlier preference."})
    with patch("app.agentic.nodes.response_node.get_llm_service", return_value=llm):
        await response_node(
            {
                "user_request": "Can you use that format again?",
                "conversation_history": [{"role": "assistant", "content": "I will keep this concise."}],
                "relevant_memories": [{"memory_type": "preference", "content": "Prefers concise answers."}],
            }
        )
    prompt = llm.generate_structured_json.await_args.args[0]
    assert "I will keep this concise." in prompt
    assert "Prefers concise answers." in prompt
