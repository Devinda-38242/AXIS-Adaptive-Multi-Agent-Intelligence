"""Tests for Phase 05.2 tool-selection evaluation."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest
from pydantic import ValidationError

from app.agentic.agents import analytics as analytics_module
from app.agentic.agents import data_processing as processing_module
from app.agentic.agents import prediction as prediction_module
from app.agentic.agents import research as research_module
from app.agentic.agents import visualization as visualization_module
from app.agentic.nodes import data_understanding_node as understanding_node_module
from app.agentic.nodes import dataset_ingestion_node as ingestion_node_module
from app.agentic.nodes import rag_retrieval_node as rag_node_module
from app.evaluation.tool_selection import (
    ExpectedCallDisposition,
    ExpectedToolCall,
    ToolCallEvent,
    ToolExecutionStatus,
    ToolSelectionCase,
    evaluate_tool_selection_case,
    evaluate_tool_selection_cases,
)


def _tool(module: str, function: str) -> str:
    return f"app.agentic.tools.{module}.{function}"


def _event(
    tool_name: str,
    status: ToolExecutionStatus = ToolExecutionStatus.SUCCEEDED,
    *,
    attempted: bool = True,
) -> ToolCallEvent:
    return ToolCallEvent(
        tool_name=tool_name,
        attempted=attempted,
        execution_status=status,
    )


def _case(
    expected: list[ExpectedToolCall],
    observed: list[ToolCallEvent],
    *,
    order_sensitive: bool = True,
    case_id: str = "case",
) -> ToolSelectionCase:
    return ToolSelectionCase(
        case_id=case_id,
        description="Tool-selection test case",
        expected_tool_calls=expected,
        observed_tool_calls=observed,
        order_sensitive=order_sensitive,
    )


def _record_sync(calls, tool_name, implementation):
    def wrapped(*args, **kwargs):
        try:
            result = implementation(*args, **kwargs)
        except Exception:
            calls.append(_event(tool_name, ToolExecutionStatus.FAILED))
            raise
        calls.append(_event(tool_name))
        return result

    return wrapped


def _record_async(calls, tool_name, implementation):
    async def wrapped(*args, **kwargs):
        try:
            result = await implementation(*args, **kwargs)
        except Exception:
            calls.append(_event(tool_name, ToolExecutionStatus.FAILED))
            raise
        calls.append(_event(tool_name))
        return result

    return wrapped


def _mock_llm(monkeypatch, module):
    service = SimpleNamespace(
        generate_text=AsyncMock(return_value="Deterministic test explanation.")
    )
    monkeypatch.setattr(module, "get_llm_service", lambda: service)
    return service


def test_case_metrics_count_failed_invocations_as_selected():
    name = _tool("analytics_tools", "descriptive_statistics")
    result = evaluate_tool_selection_case(
        _case(
            [ExpectedToolCall(tool_name=name)],
            [_event(name, ToolExecutionStatus.FAILED)],
        )
    )

    assert result.metrics.true_positives == 1
    assert result.metrics.false_positives == 0
    assert result.metrics.false_negatives == 0
    assert result.metrics.exact_match is True
    assert result.metrics.execution_failures == 1
    assert result.metrics.execution_success_rate == 0.0
    assert result.checks[0].passed is True


def test_case_metrics_report_missing_unexpected_and_duplicate_calls():
    required = _tool("analytics_tools", "descriptive_statistics")
    expected_second = _tool("analytics_tools", "correlation_analysis")
    unexpected = _tool("analytics_tools", "distribution_analysis")
    result = evaluate_tool_selection_case(
        _case(
            [
                ExpectedToolCall(tool_name=required),
                ExpectedToolCall(tool_name=required),
                ExpectedToolCall(tool_name=expected_second),
            ],
            [
                _event(required),
                _event(required),
                _event(unexpected),
            ],
            order_sensitive=False,
        )
    )

    assert result.metrics.true_positives == 2
    assert result.metrics.false_positives == 1
    assert result.metrics.false_negatives == 1
    assert result.metrics.precision == pytest.approx(2 / 3)
    assert result.metrics.recall == pytest.approx(2 / 3)
    assert result.metrics.f1_score == pytest.approx(2 / 3)
    assert [call.tool_name for call in result.missing_calls] == [
        expected_second
    ]
    assert [call.tool_name for call in result.unexpected_calls] == [
        unexpected
    ]


def test_allowed_alternative_satisfies_expected_operation():
    expected = _tool("analytics_tools", "correlation_analysis")
    alternative = _tool("visualization_tools", "create_correlation_heatmap")
    result = evaluate_tool_selection_case(
        _case(
            [
                ExpectedToolCall(
                    tool_name=expected,
                    alternatives=[alternative],
                )
            ],
            [_event(alternative)],
        )
    )

    assert result.metrics.exact_match is True
    assert result.metrics.true_positives == 1
    assert result.matched_calls[0].observed_tool_name == alternative


def test_ambiguous_alternatives_use_maximum_one_to_one_matching():
    tool_x = _tool("analytics_tools", "correlation_analysis")
    tool_y = _tool("visualization_tools", "create_correlation_heatmap")
    result = evaluate_tool_selection_case(
        _case(
            [
                ExpectedToolCall(
                    tool_name=tool_x,
                    alternatives=[tool_y],
                ),
                ExpectedToolCall(tool_name=tool_x),
            ],
            [_event(tool_x), _event(tool_y)],
            order_sensitive=False,
            case_id="ambiguous-alternative-matching",
        )
    )

    assert result.metrics.true_positives == 2
    assert result.metrics.false_positives == 0
    assert result.metrics.false_negatives == 0
    assert result.metrics.exact_match is True


def test_skipped_and_inapplicable_calls_are_not_false_negatives():
    skipped = _tool("analytics_tools", "group_analysis")
    required = _tool("analytics_tools", "descriptive_statistics")
    result = evaluate_tool_selection_case(
        _case(
            [
                ExpectedToolCall(
                    tool_name=skipped,
                    disposition=ExpectedCallDisposition.SKIPPED,
                    reason="group_by was omitted",
                ),
                ExpectedToolCall(
                    tool_name=_tool("prediction_tools", "train_regression_model"),
                    disposition=ExpectedCallDisposition.INAPPLICABLE,
                ),
                ExpectedToolCall(tool_name=required),
            ],
            [_event(required)],
        )
    )

    assert result.metrics.expected_call_count == 1
    assert result.metrics.false_negatives == 0
    assert result.metrics.exact_match is True


def test_invoking_an_explicitly_skipped_tool_is_unexpected():
    skipped = _tool("analytics_tools", "group_analysis")
    result = evaluate_tool_selection_case(
        _case(
            [
                ExpectedToolCall(
                    tool_name=skipped,
                    disposition=ExpectedCallDisposition.SKIPPED,
                )
            ],
            [_event(skipped)],
        )
    )

    assert result.metrics.false_positives == 1
    assert result.metrics.false_negatives == 0
    assert result.metrics.exact_match is False


def test_multiset_matching_does_not_hide_wrong_call_order():
    inspect = _tool("data_processing_tools", "inspect_dataset")
    clean = _tool("data_processing_tools", "clean_dataset")
    result = evaluate_tool_selection_case(
        _case(
            [
                ExpectedToolCall(tool_name=inspect),
                ExpectedToolCall(tool_name=clean),
                ExpectedToolCall(tool_name=inspect),
            ],
            [
                _event(inspect),
                _event(inspect),
                _event(clean),
            ],
        )
    )

    assert result.metrics.true_positives == 3
    assert result.metrics.false_positives == 0
    assert result.metrics.false_negatives == 0
    assert result.metrics.order_correct is False
    assert result.metrics.exact_match is False


def test_order_can_be_disabled_without_changing_multiset_counts():
    first = _tool("data_processing_tools", "inspect_dataset")
    second = _tool("data_processing_tools", "clean_dataset")
    result = evaluate_tool_selection_case(
        _case(
            [
                ExpectedToolCall(tool_name=first),
                ExpectedToolCall(tool_name=second),
            ],
            [_event(second), _event(first)],
            order_sensitive=False,
        )
    )

    assert result.metrics.true_positives == 2
    assert result.metrics.order_correct is None
    assert result.metrics.exact_match is True


def test_empty_lists_have_explicit_zero_rate_and_exact_match_behaviour():
    result = evaluate_tool_selection_case(_case([], []))

    assert result.metrics.true_positives == 0
    assert result.metrics.precision == 0.0
    assert result.metrics.recall == 0.0
    assert result.metrics.f1_score == 0.0
    assert result.metrics.exact_match is True
    assert result.metrics.execution_success_rate is None


def test_no_observed_calls_yields_zero_recall_and_expected_false_negative():
    result = evaluate_tool_selection_case(
        _case(
            [
                ExpectedToolCall(
                    tool_name=_tool("rag_tools", "retrieve_rag_context")
                )
            ],
            [],
        )
    )

    assert result.metrics.precision == 0.0
    assert result.metrics.recall == 0.0
    assert result.metrics.false_negatives == 1
    assert result.metrics.exact_match is False


def test_unattempted_events_do_not_count_as_tool_selections():
    name = _tool("rag_tools", "retrieve_rag_context")
    result = evaluate_tool_selection_case(
        _case(
            [ExpectedToolCall(tool_name=name)],
            [
                _event(
                    name,
                    ToolExecutionStatus.UNKNOWN,
                    attempted=False,
                )
            ],
        )
    )

    assert result.metrics.observed_call_count == 0
    assert result.metrics.false_negatives == 1
    assert result.metrics.execution_outcomes_unknown == 0


def test_macro_and_micro_aggregation_use_the_documented_averages():
    function = _tool("analytics_tools", "descriptive_statistics")
    aggregate = evaluate_tool_selection_cases(
        [
            _case(
                [ExpectedToolCall(tool_name=function)],
                [_event(function)],
                case_id="exact",
            ),
            _case(
                [
                    ExpectedToolCall(tool_name=function),
                    ExpectedToolCall(tool_name=function),
                ],
                [_event(function, ToolExecutionStatus.FAILED)],
                case_id="partial",
            ),
        ]
    )

    assert aggregate.micro.true_positives == 2
    assert aggregate.micro.false_positives == 0
    assert aggregate.micro.false_negatives == 1
    assert aggregate.micro.precision == 1.0
    assert aggregate.micro.recall == pytest.approx(2 / 3)
    assert aggregate.micro.f1_score == pytest.approx(0.8)
    assert aggregate.micro.exact_match_rate == 0.5
    assert aggregate.micro.execution_success_rate == 0.5
    assert aggregate.macro.precision == 1.0
    assert aggregate.macro.recall == 0.75
    assert aggregate.macro.f1_score == pytest.approx((1 + 2 / 3) / 2)


def test_aggregate_empty_cases_define_micro_and_macro_denominators():
    result = evaluate_tool_selection_cases([])

    assert result.case_results == []
    assert result.micro.precision == 0.0
    assert result.micro.recall == 0.0
    assert result.micro.f1_score == 0.0
    assert result.micro.exact_match_rate is None
    assert result.macro.precision is None
    assert result.macro.execution_success_rate is None


def test_aggregate_rejects_duplicate_case_identifiers():
    case = _case([], [], case_id="duplicate")
    with pytest.raises(ValueError, match="identifiers must be unique"):
        evaluate_tool_selection_cases([case, case])


def test_malformed_tool_calls_and_unbounded_metadata_are_rejected():
    with pytest.raises(ValidationError):
        ToolCallEvent(tool_name="not_module_qualified")

    with pytest.raises(ValidationError):
        ToolCallEvent(tool_name="app.agentic.tools. bad_name")

    with pytest.raises(ValidationError):
        ToolCallEvent(
            tool_name=_tool("rag_tools", "retrieve_rag_context"),
            metadata={"document_text": "private document data"},
        )

    repeated_alternative = _tool("analytics_tools", "descriptive_statistics")
    with pytest.raises(ValidationError):
        ExpectedToolCall(
            tool_name=repeated_alternative,
            alternatives=[repeated_alternative],
        )

    with pytest.raises(ValidationError):
        ToolSelectionCase(
            case_id="bad",
            description="Malformed observed calls",
            observed_tool_calls=[{"tool_name": "not_module_qualified"}],
        )


@pytest.mark.asyncio
async def test_data_understanding_node_calls_dataset_profile(monkeypatch):
    calls = []
    original_profile = understanding_node_module.profile_dataset
    profile_name = _tool("dataset_profiling_tools", "profile_dataset")

    def profile_spy(df):
        result = original_profile(df)
        calls.append(_event(profile_name))
        return result

    monkeypatch.setattr(
        understanding_node_module,
        "profile_dataset",
        profile_spy,
    )
    agent = Mock()
    agent.analyse_dataset = AsyncMock(return_value="Profile interpreted.")
    monkeypatch.setattr(
        understanding_node_module,
        "DataUnderstandingAgent",
        lambda: agent,
    )
    dataset = pd.DataFrame({"value": [1, 2, 3]})

    await understanding_node_module.data_understanding_node(
        {"user_request": "Profile data", "original_df": dataset}
    )
    evaluation = evaluate_tool_selection_case(
        _case(
            [ExpectedToolCall(tool_name=profile_name)],
            calls,
            case_id="data-understanding-node",
        )
    )

    assert evaluation.metrics.exact_match is True
    agent.analyse_dataset.assert_awaited_once()


@pytest.mark.asyncio
async def test_data_processing_agent_calls_inspect_clean_inspect(monkeypatch):
    calls = []
    inspect_name = _tool("data_processing_tools", "inspect_dataset")
    clean_name = _tool("data_processing_tools", "clean_dataset")
    monkeypatch.setattr(
        processing_module,
        "inspect_dataset",
        _record_sync(calls, inspect_name, lambda df: {"rows": len(df)}),
    )
    monkeypatch.setattr(
        processing_module,
        "clean_dataset",
        _record_sync(
            calls,
            clean_name,
            lambda df, **kwargs: (
                df.copy(),
                {"processing_successful": True},
            ),
        ),
    )
    _mock_llm(monkeypatch, processing_module)
    agent = processing_module.DataProcessingAgent()
    dataset = pd.DataFrame({"value": [1, 2]})

    await agent.process_dataset(dataset)
    evaluation = evaluate_tool_selection_case(
        _case(
            [
                ExpectedToolCall(tool_name=inspect_name),
                ExpectedToolCall(tool_name=clean_name),
                ExpectedToolCall(tool_name=inspect_name),
            ],
            calls,
            case_id="data-processing-agent",
        )
    )

    assert evaluation.metrics.exact_match is True
    assert [call.tool_name for call in calls] == [
        inspect_name,
        clean_name,
        inspect_name,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("group_by", "include_group_call"),
    [(None, False), ("department", True)],
)
async def test_analytics_agent_calls_fixed_and_conditional_tools(
    monkeypatch,
    group_by,
    include_group_call,
):
    calls = []
    names = {
        "descriptive": _tool("analytics_tools", "descriptive_statistics"),
        "correlation": _tool("analytics_tools", "correlation_analysis"),
        "distribution": _tool("analytics_tools", "distribution_analysis"),
        "group": _tool("analytics_tools", "group_analysis"),
    }

    def install(name, tool_name, result):
        monkeypatch.setattr(
            analytics_module,
            name,
            _record_sync(calls, tool_name, lambda *args, **kwargs: result),
        )

    install("descriptive_statistics", names["descriptive"], {})
    install("correlation_analysis", names["correlation"], {})
    install("distribution_analysis", names["distribution"], {})
    install("group_analysis", names["group"], {})
    _mock_llm(monkeypatch, analytics_module)
    agent = analytics_module.AnalyticsAgent()
    expected = [
        ExpectedToolCall(tool_name=names["descriptive"]),
        ExpectedToolCall(tool_name=names["correlation"]),
        ExpectedToolCall(tool_name=names["distribution"]),
    ]
    if include_group_call:
        expected.append(ExpectedToolCall(tool_name=names["group"]))

    await agent.analyse_dataset(
        pd.DataFrame({"department": ["A", "B"], "value": [1, 2]}),
        group_by=group_by,
    )
    evaluation = evaluate_tool_selection_case(
        _case(expected, calls, case_id=f"analytics-group-{include_group_call}")
    )

    assert evaluation.metrics.exact_match is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task_type", "selected_name"),
    [
        ("regression", "train_regression_model"),
        ("classification", "train_classification_model"),
    ],
)
async def test_prediction_agent_dispatches_by_task_type(
    monkeypatch,
    task_type,
    selected_name,
):
    calls = []
    regression_name = _tool("prediction_tools", "train_regression_model")
    classification_name = _tool(
        "prediction_tools",
        "train_classification_model",
    )

    def training_result(*args, **kwargs):
        return {
            "task_type": task_type,
            "metrics": {},
            "model": object(),
        }

    monkeypatch.setattr(
        prediction_module,
        "train_regression_model",
        _record_sync(calls, regression_name, training_result),
    )
    monkeypatch.setattr(
        prediction_module,
        "train_classification_model",
        _record_sync(calls, classification_name, training_result),
    )
    _mock_llm(monkeypatch, prediction_module)
    agent = prediction_module.PredictionAgent()

    await agent.predict_dataset(
        df=pd.DataFrame({"feature": [1, 2], "target": [0, 1]}),
        target_column="target",
        feature_columns=["feature"],
        task_type=task_type,
    )
    evaluation = evaluate_tool_selection_case(
        _case(
            [ExpectedToolCall(tool_name=_tool("prediction_tools", selected_name))],
            calls,
            case_id=f"prediction-{task_type}",
        )
    )

    assert evaluation.metrics.exact_match is True


def test_prediction_agent_dispatches_new_data_to_predict_values(monkeypatch):
    calls = []
    predict_name = _tool("prediction_tools", "predict_values")
    monkeypatch.setattr(
        prediction_module,
        "predict_values",
        _record_sync(calls, predict_name, lambda model, input_data: [42]),
    )
    agent = prediction_module.PredictionAgent()

    assert agent.predict_new_data(
        trained_model=object(),
        new_data=pd.DataFrame({"feature": [1]}),
    ) == [42]
    evaluation = evaluate_tool_selection_case(
        _case(
            [ExpectedToolCall(tool_name=predict_name)],
            calls,
            case_id="prediction-new-data",
        )
    )

    assert evaluation.metrics.exact_match is True


@pytest.mark.asyncio
async def test_visualization_agent_dispatches_all_supported_chart_types(monkeypatch):
    calls = []
    chart_functions = {
        "histogram": "create_histogram",
        "bar": "create_bar_chart",
        "scatter": "create_scatter_plot",
        "heatmap": "create_correlation_heatmap",
        "box": "create_box_plot",
        "line": "create_line_chart",
    }
    chart_requests = [
        {"chart_type": "histogram"},
        {"chart_type": "bar"},
        {"chart_type": "scatter"},
        {"chart_type": "heatmap"},
        {"chart_type": "box"},
        {"chart_type": "line"},
    ]
    expected = []

    for chart_type, function_name in chart_functions.items():
        tool_name = _tool("visualization_tools", function_name)
        expected.append(ExpectedToolCall(tool_name=tool_name))
        monkeypatch.setattr(
            visualization_module,
            function_name,
            _record_sync(
                calls,
                tool_name,
                lambda df, _chart_type=chart_type, **kwargs: {
                    "chart_type": _chart_type,
                    "title": _chart_type,
                    "figure": {"data": [{"type": "bar"}], "layout": {}},
                },
            ),
        )

    _mock_llm(monkeypatch, visualization_module)
    agent = visualization_module.VisualizationAgent()
    await agent.visualize_dataset(
        pd.DataFrame({"value": [1, 2]}),
        chart_requests,
    )
    evaluation = evaluate_tool_selection_case(
        _case(
            expected,
            calls,
            case_id="visualization-all-chart-types",
        )
    )

    assert evaluation.metrics.exact_match is True
    assert [call.tool_name for call in calls] == [
        _tool("visualization_tools", function)
        for function in chart_functions.values()
    ]


@pytest.mark.asyncio
async def test_research_agent_calls_source_search_without_live_providers(monkeypatch):
    calls = []
    search_name = _tool("research_tools", "search_research_sources")

    async def fake_search(*args, **kwargs):
        return {
            "results": [{"title": "Mocked source", "provider": "mock"}],
            "provider_errors": [],
            "search_status": "success",
        }

    monkeypatch.setattr(
        research_module,
        "search_research_sources",
        _record_async(calls, search_name, fake_search),
    )
    _mock_llm(monkeypatch, research_module)
    agent = research_module.ResearchAgent()

    await agent.research_topic("A deterministic research query")
    evaluation = evaluate_tool_selection_case(
        _case(
            [ExpectedToolCall(tool_name=search_name)],
            calls,
            case_id="research-agent",
        )
    )

    assert evaluation.metrics.exact_match is True


@pytest.mark.asyncio
async def test_ingestion_node_records_load_dataset_call(monkeypatch):
    calls = []
    load_name = _tool("data_ingestion_tools", "load_dataset")
    dataset = pd.DataFrame({"value": [1]})
    monkeypatch.setattr(
        ingestion_node_module,
        "load_dataset",
        _record_sync(
            calls,
            load_name,
            lambda file_path: (dataset, {"ingestion_successful": True}),
        ),
    )

    await ingestion_node_module.dataset_ingestion_node(
        {
            "user_request": "Load data",
            "dataset_reference": "local-test.csv",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }
    )
    evaluation = evaluate_tool_selection_case(
        _case(
            [ExpectedToolCall(tool_name=load_name)],
            calls,
            case_id="dataset-ingestion-node",
        )
    )

    assert evaluation.metrics.exact_match is True


@pytest.mark.asyncio
async def test_ingestion_node_explicitly_skips_loading_existing_dataset(
    monkeypatch,
):
    calls = []
    load_name = _tool("data_ingestion_tools", "load_dataset")
    load_spy = Mock(side_effect=lambda *args, **kwargs: None)
    monkeypatch.setattr(
        ingestion_node_module,
        "load_dataset",
        load_spy,
    )

    await ingestion_node_module.dataset_ingestion_node(
        {
            "user_request": "Use the supplied data",
            "original_df": pd.DataFrame({"value": [1]}),
            "dataset_reference": "unused.csv",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }
    )
    evaluation = evaluate_tool_selection_case(
        _case(
            [
                ExpectedToolCall(
                    tool_name=load_name,
                    disposition=ExpectedCallDisposition.SKIPPED,
                    reason="A dataset is already present in workflow state",
                )
            ],
            calls,
            case_id="dataset-ingestion-skip-existing",
        )
    )

    load_spy.assert_not_called()
    assert evaluation.metrics.exact_match is True


@pytest.mark.asyncio
async def test_rag_node_records_retrieval_call_without_vector_store(monkeypatch):
    calls = []
    retrieve_name = _tool("rag_tools", "retrieve_rag_context")

    async def fake_retrieve(*args, **kwargs):
        return {
            "status": "empty",
            "context": "",
            "documents": [],
            "source_count": 0,
        }

    monkeypatch.setattr(
        rag_node_module,
        "retrieve_rag_context",
        _record_async(calls, retrieve_name, fake_retrieve),
    )

    await rag_node_module.rag_retrieval_node(
        {
            "user_request": "Retrieve relevant material",
            "rag_options": {"enabled": True},
        }
    )
    evaluation = evaluate_tool_selection_case(
        _case(
            [ExpectedToolCall(tool_name=retrieve_name)],
            calls,
            case_id="rag-retrieval-node",
        )
    )

    assert evaluation.metrics.exact_match is True


@pytest.mark.asyncio
async def test_rag_node_explicitly_skips_when_disabled(monkeypatch):
    calls = []
    retrieve_name = _tool("rag_tools", "retrieve_rag_context")
    retrieve_spy = AsyncMock()
    monkeypatch.setattr(
        rag_node_module,
        "retrieve_rag_context",
        retrieve_spy,
    )

    await rag_node_module.rag_retrieval_node(
        {
            "user_request": "Do not retrieve",
            "rag_options": {"enabled": False},
        }
    )
    evaluation = evaluate_tool_selection_case(
        _case(
            [
                ExpectedToolCall(
                    tool_name=retrieve_name,
                    disposition=ExpectedCallDisposition.SKIPPED,
                    reason="RAG was disabled",
                )
            ],
            calls,
            case_id="rag-disabled",
        )
    )

    retrieve_spy.assert_not_awaited()
    assert evaluation.metrics.exact_match is True


@pytest.mark.asyncio
async def test_failed_real_agent_call_counts_as_selected_not_successful(
    monkeypatch,
):
    calls = []
    selected_name = _tool("analytics_tools", "descriptive_statistics")

    def fail_after_recording(*args, **kwargs):
        calls.append(_event(selected_name, ToolExecutionStatus.FAILED))
        raise ValueError("Deterministic tool failure")

    monkeypatch.setattr(
        analytics_module,
        "descriptive_statistics",
        fail_after_recording,
    )
    _mock_llm(monkeypatch, analytics_module)
    agent = analytics_module.AnalyticsAgent()

    with pytest.raises(ValueError, match="Deterministic tool failure"):
        await agent.analyse_dataset(pd.DataFrame({"value": [1, 2]}))

    evaluation = evaluate_tool_selection_case(
        _case(
            [ExpectedToolCall(tool_name=selected_name)],
            calls,
            case_id="failed-analytics-call",
        )
    )

    assert evaluation.metrics.true_positives == 1
    assert evaluation.metrics.false_negatives == 0
    assert evaluation.metrics.exact_match is True
    assert evaluation.metrics.execution_success_rate == 0.0
