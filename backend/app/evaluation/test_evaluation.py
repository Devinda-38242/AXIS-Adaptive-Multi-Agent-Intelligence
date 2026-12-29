"""Comprehensive deterministic pytest suite for AXIS Phase 05.1 agent evaluation."""

import math

import numpy as np
import pandas as pd
import pytest

from app.evaluation import (
    AGENT_EVALUATORS,
    CheckCategory,
    evaluate_agent_output,
    evaluate_analytics,
    evaluate_data_processing,
    evaluate_data_understanding,
    evaluate_prediction,
    evaluate_reporting,
    evaluate_research,
    evaluate_visualization,
    evaluate_workflow_agents,
)
from app.evaluation.helpers import is_finite_number, text_has_section


# ---------------------------------------------------------------------------
# 1. Data Understanding Agent
# ---------------------------------------------------------------------------


def test_data_understanding_full_pass():
    output = """
    1. Dataset Overview: Contains 100 rows and 4 columns.
    2. Column Understanding: sales, profit, region, date.
    3. Data Types: numeric floats and categorical strings.
    4. Data Quality Observations: 2 missing values in region.
    5. Potential Analysis Opportunities: Trend and correlation analysis.
    6. Recommendations for the Data Processing Agent: Impute missing values.
    """
    result = evaluate_data_understanding(output)
    assert result.agent_name == "data_understanding"
    assert result.failed_checks == 0
    assert result.overall_score == 1.0
    assert result.passed_checks == result.total_checks
    assert result.details["deterministic_score"] == 1.0
    assert result.details["qualitative_score"] == 1.0


def test_data_understanding_empty_and_invalid():
    for bad in ("", "   ", None, 123):
        result = evaluate_data_understanding(bad)
        assert result.overall_score == 0.0
        assert result.passed_checks == 0
        assert result.failed_checks == result.total_checks


def test_data_understanding_partial_sections_transparent_score():
    partial = "Dataset Overview: small dataset with columns A and B." * 3
    result = evaluate_data_understanding(partial)
    assert 0.0 < result.overall_score < 1.0
    assert result.overall_score == round(result.passed_checks / result.total_checks, 4)
    assert result.passed_checks + result.failed_checks == result.total_checks


# ---------------------------------------------------------------------------
# 2. Data Processing Agent
# ---------------------------------------------------------------------------


def test_data_processing_full_pass():
    orig_df = pd.DataFrame({"a": [1, 1, 2, None], "b": [10, 10, 20, 30]})
    proc_df = pd.DataFrame({"a": [1.0, 2.0, 1.5], "b": [10, 20, 30]})
    report = {
        "duplicates_removed": 1,
        "original_inspection": {
            "shape": (4, 2),
            "missing_values": {"a": 1, "b": 0},
            "duplicate_rows": 1,
        },
        "processed_inspection": {
            "shape": (3, 2),
            "missing_values": {"a": 0, "b": 0},
            "duplicate_rows": 0,
        },
        "explanation": "Removed 1 duplicate row and imputed missing values in column a.",
    }
    result = evaluate_data_processing((proc_df, report), original_df=orig_df)
    assert result.failed_checks == 0
    assert result.overall_score == 1.0
    assert result.details["duplicates_removed"] == 1
    assert result.details["original_missing"] == 1
    assert result.details["processed_missing"] == 0


def test_data_processing_inconsistent_and_unavailable_explanation():
    proc_df = pd.DataFrame({"a": [1, 2]})
    report = {
        "duplicates_removed": 5,  # inconsistent with row delta
        "original_inspection": {"shape": (3, 1), "missing_values": {"a": 0}},
        "processed_inspection": {"shape": (2, 1), "missing_values": {"a": 0}, "duplicate_rows": 1},
        "explanation": "Dataset cleaning completed successfully, but the AI-generated explanation was unavailable: timeout",
    }
    result = evaluate_data_processing((proc_df, report))
    failed_names = {c.name for c in result.checks if not c.passed}
    assert "row_and_duplicate_consistency" in failed_names
    assert "duplicates_removed_verified" in failed_names
    assert "explanation_available" in failed_names


def test_data_processing_invalid_output():
    result = evaluate_data_processing(None)
    assert result.overall_score == 0.0
    assert result.failed_checks == 1


# ---------------------------------------------------------------------------
# 3. Analytics Agent
# ---------------------------------------------------------------------------


def test_analytics_full_pass_with_group_analysis():
    output = {
        "analysis_results": {
            "dataset_overview": {"rows": 10, "columns": 2},
            "descriptive_statistics": {"sales": {"mean": 120.5, "std": 15.2}},
            "correlation_analysis": {
                "correlation_matrix": {
                    "sales": {"sales": 1.0, "profit": 0.85},
                    "profit": {"sales": 0.85, "profit": 1.0},
                }
            },
            "distribution_analysis": {"sales": {"skew": 0.1}},
            "group_analysis": {"by_region": {"North": 130.0}},
        },
        "explanation": "Sales and profit show a strong positive association.",
        "explanation_status": "success",
    }
    result = evaluate_analytics(output, expect_group_analysis=True)
    assert result.failed_checks == 0
    assert result.overall_score == 1.0


def test_analytics_detects_non_finite_and_out_of_range_correlation():
    output = {
        "analysis_results": {
            "dataset_overview": {"rows": 5},
            "descriptive_statistics": {"x": {"mean": math.nan}},
            "correlation_analysis": {
                "correlation_matrix": {"x": {"y": 1.5}}
            },
            "distribution_analysis": {"x": {"skew": 0.0}},
            "group_analysis": None,
        },
        "explanation": None,
        "explanation_status": "unavailable",
    }
    result = evaluate_analytics(output, expect_group_analysis=True)
    failed = {c.name for c in result.checks if not c.passed}
    assert "numerical_finiteness" in failed
    assert "correlation_bounds_valid" in failed
    assert "group_analysis_present" in failed
    assert "explanation_available" in failed
    assert "explanation_status_consistent" not in failed


def test_analytics_invalid_output():
    result = evaluate_analytics({"bad": True})
    assert result.overall_score == 0.0
    assert result.failed_checks == 1


# ---------------------------------------------------------------------------
# 4. Prediction Agent
# ---------------------------------------------------------------------------


def test_prediction_regression_full_pass():
    output = {
        "prediction_results": {
            "task_type": "regression",
            "metrics": {"mae": 2.5, "rmse": 3.1, "r2_score": 0.88},
            "predictions": [10.0, 20.0, 30.0],
            "actual_values": [12.0, 19.0, 29.0],
        },
        "explanation": "Model explains 88% of variance on the test split.",
        "explanation_status": "success",
        "model": object(),
    }
    result = evaluate_prediction(output)
    assert result.failed_checks == 0
    assert result.overall_score == 1.0


def test_prediction_classification_full_pass_and_bad_metrics():
    good = {
        "prediction_results": {
            "task_type": "classification",
            "metrics": {
                "accuracy": 0.9,
                "precision": 0.85,
                "recall": 0.92,
                "f1_score": 0.88,
            },
            "confusion_matrix": [[4, 1], [1, 5]],
            "predictions": ["Pass", "Fail"],
            "actual_values": ["Pass", "Fail"],
        },
        "explanation": "Strong classification performance.",
        "explanation_status": "success",
    }
    assert evaluate_prediction(good).overall_score == 1.0

    bad = {
        "prediction_results": {
            "task_type": "regression",
            "metrics": {"mae": 5.0, "rmse": 2.0, "r2_score": 0.5},  # rmse < mae impossible
            "predictions": [],
            "actual_values": [1.0],
        },
        "explanation": "Mismatch status.",
        "explanation_status": "unavailable",  # contradicts non-empty explanation
    }
    res = evaluate_prediction(bad)
    failed = {c.name for c in res.checks if not c.passed}
    assert "regression_error_consistency" in failed
    assert "predictions_non_empty" in failed
    assert "predictions_match_actuals_length" in failed
    assert "explanation_status_consistent" in failed


# ---------------------------------------------------------------------------
# 5. Visualization Agent
# ---------------------------------------------------------------------------


def test_visualization_full_pass_and_errors():
    output = {
        "charts": [
            {
                "chart_index": 0,
                "chart_type": "histogram",
                "title": "Sales Distribution",
                "figure": {
                    "data": [{"type": "histogram", "x": [1, 2, 3]}],
                    "layout": {"title": "Sales Distribution"},
                },
            }
        ],
        "chart_count": 1,
        "chart_errors": [{"chart_index": 1, "error": "Column not found"}],
        "explanation": "Histogram shows the sales distribution.",
        "explanation_status": "success",
    }
    result = evaluate_visualization(output, requested_count=2)
    assert result.failed_checks == 0
    assert result.overall_score == 1.0


def test_visualization_invalid_figure_and_count_mismatch():
    bad = {
        "charts": [{"chart_index": 0, "figure": {"data": []}}],
        "chart_count": 3,
        "chart_errors": [],
        "explanation": None,
    }
    result = evaluate_visualization(bad, requested_count=2)
    failed = {c.name for c in result.checks if not c.passed}
    assert "chart_count_consistent" in failed
    assert "requested_vs_generated_accounted" in failed
    assert "figure_structure_valid" in failed
    assert "explanation_available" in failed


# ---------------------------------------------------------------------------
# 6. Research Agent
# ---------------------------------------------------------------------------


def test_research_full_pass_and_missing_metadata():
    good = {
        "query": "multi-agent data analysis",
        "search_status": "success",
        "source_count": 1,
        "sources": [
            {
                "title": "Adaptive Multi-Agent Systems",
                "doi": "10.1000/xyz",
                "provider": "openalex",
            }
        ],
        "document_source_count": 0,
        "document_sources": [],
        "research_summary": "Key finding supported by the source.",
        "synthesis_status": "success",
    }
    assert evaluate_research(good).overall_score == 1.0

    no_evidence = {
        "query": "obscure topic",
        "search_status": "empty",
        "source_count": 0,
        "sources": [],
        "document_source_count": 0,
        "document_sources": [],
        "research_summary": "",
        "synthesis_status": "unavailable",
    }
    res_empty = evaluate_research(no_evidence)
    failed_empty = {c.name for c in res_empty.checks if not c.passed}
    assert "synthesis_status_consistent" not in failed_empty
    assert "research_summary_available" in failed_empty

    bad = {
        "query": "topic",
        "source_count": 2,
        "sources": [{"title": ""}],  # missing title and provenance
        "document_source_count": 0,
        "document_sources": [],
        "research_summary": "",
        "synthesis_status": "success",  # contradicts empty summary
    }
    res_bad = evaluate_research(bad)
    failed_bad = {c.name for c in res_bad.checks if not c.passed}
    assert "source_count_consistent" in failed_bad
    assert "source_metadata_complete" in failed_bad
    assert "synthesis_status_consistent" in failed_bad


# ---------------------------------------------------------------------------
# 7. Reporting Agent & Runner
# ---------------------------------------------------------------------------


def test_reporting_full_pass_and_missing_section_disclosure():
    output = {
        "report": (
            "# Executive Summary\nAnalysis complete.\n"
            "Note: Research was unavailable (missing section).\n"
            "# Limitations and Recommendations\nUse larger sample sizes."
        ),
        "report_status": "success",
        "missing_sections": ["Research"],
        "prepared_data": {
            "data_understanding": "ok",
            "data_processing": {"done": True},
            "analytics": {"analysis_results": {}},
            "prediction": {"prediction_results": {}},
            "visualization": {"chart_count": 1},
            "research": None,
        },
    }
    result = evaluate_reporting(output)
    assert result.failed_checks == 0
    assert result.overall_score == 1.0


def test_reporting_undisclosed_missing_section_fails_qualitative_check():
    output = {
        "report": "# Executive Summary\nEverything looks great.\n# Conclusion\nDone.",
        "report_status": "success",
        "missing_sections": ["Prediction"],
        "prepared_data": {
            "data_understanding": "ok",
            "data_processing": {"done": True},
            "analytics": {"analysis_results": {}},
            "prediction": None,
            "visualization": {"chart_count": 1},
            "research": None,  # omitted from missing_sections!
        },
    }
    result = evaluate_reporting(output)
    failed = {c.name for c in result.checks if not c.passed}
    assert "missing_sections_consistent_with_data" in failed
    assert "missing_sections_disclosed" in failed


def test_runner_evaluates_all_registered_agents_and_rejects_unknown():
    assert len(AGENT_EVALUATORS) == 7

    with pytest.raises(ValueError, match="Unsupported agent name"):
        evaluate_agent_output("unknown_agent", {})

    summary = evaluate_workflow_agents(
        {
            "data_understanding": "x",
            "analytics": None,
            "ignored_key": {"foo": "bar"},
        }
    )
    assert summary["total_agents_evaluated"] == 2
    assert summary["total_checks"] == (
        summary["agent_results"]["data_understanding"].total_checks
        + summary["agent_results"]["analytics"].total_checks
    )
    assert summary["overall_score"] == round(
        summary["passed_checks"] / summary["total_checks"], 4
    )
    assert any(
        c.category == CheckCategory.DETERMINISTIC
        for c in summary["agent_results"]["analytics"].checks
    )


# ---------------------------------------------------------------------------
# Targeted refinement tests (NumPy, correlations, research, reporting, headings)
# ---------------------------------------------------------------------------


def test_is_finite_number_supports_numpy_and_rejects_booleans_and_non_finite():
    # Valid Python & NumPy scalars
    assert is_finite_number(0) is True
    assert is_finite_number(3.14) is True
    assert is_finite_number(np.int64(42)) is True
    assert is_finite_number(np.int32(-7)) is True
    assert is_finite_number(np.float64(1.25)) is True
    assert is_finite_number(np.float32(-0.5)) is True

    # Rejected booleans, non-finite values, strings, None
    assert is_finite_number(True) is False
    assert is_finite_number(False) is False
    assert is_finite_number(np.bool_(True)) is False
    assert is_finite_number(np.nan) is False
    assert is_finite_number(np.inf) is False
    assert is_finite_number(-np.inf) is False
    assert is_finite_number(math.nan) is False
    assert is_finite_number(math.inf) is False
    assert is_finite_number("3.14") is False
    assert is_finite_number(None) is False


def test_analytics_correlation_rejects_strings_and_invalid_values_but_allows_none():
    valid_with_none = {
        "analysis_results": {
            "dataset_overview": {"rows": 5},
            "descriptive_statistics": {"x": {"mean": np.float64(2.5)}},
            "correlation_analysis": {
                "correlation_matrix": {
                    "x": {"x": np.float64(1.0), "const": None},
                    "const": {"x": None, "const": None},
                }
            },
            "distribution_analysis": {"x": {"skew": np.float32(0.0)}},
        },
        "explanation": "Constant column has undefined correlation.",
        "explanation_status": "success",
    }
    res_valid = evaluate_analytics(valid_with_none)
    assert res_valid.failed_checks == 0
    assert res_valid.overall_score == 1.0

    malformed = {
        "analysis_results": {
            "dataset_overview": {"rows": 5},
            "descriptive_statistics": {"x": {"mean": 1.0}},
            "correlation_analysis": {
                "correlation_matrix": {
                    "x": {"y": "0.85", "z": True},
                }
            },
            "distribution_analysis": {"x": {"skew": 0.0}},
        },
        "explanation": "Some explanation.",
        "explanation_status": "success",
    }
    res_bad = evaluate_analytics(malformed)
    failed = {c.name for c in res_bad.checks if not c.passed}
    assert "correlation_bounds_valid" in failed


def test_research_rejects_whitespace_only_metadata_fields():
    whitespace_source = {
        "query": "agentic evaluation",
        "search_status": "success",
        "source_count": 1,
        "sources": [
            {
                "title": "   ",
                "doi": "   ",
                "url": "\t\n",
                "provider": "  ",
            }
        ],
        "document_source_count": 0,
        "document_sources": [],
        "research_summary": "Summary present.",
        "synthesis_status": "success",
    }
    res = evaluate_research(whitespace_source)
    failed = {c.name for c in res.checks if not c.passed}
    assert "source_metadata_complete" in failed

    whitespace_provenance = {
        "query": "agentic evaluation",
        "search_status": "success",
        "source_count": 1,
        "sources": [
            {
                "title": "Valid Title",
                "doi": "   ",
                "url": "",
                "provider": "   ",
            }
        ],
        "document_source_count": 0,
        "document_sources": [],
        "research_summary": "Summary present.",
        "synthesis_status": "success",
    }
    res2 = evaluate_research(whitespace_provenance)
    failed2 = {c.name for c in res2.checks if not c.passed}
    assert "source_metadata_complete" in failed2


def test_reporting_bidirectional_missing_section_consistency():
    # Direction 2: Prediction is marked missing, yet prepared_data has it populated.
    falsely_missing = {
        "report": "# Executive Summary\nReport text.\nPrediction was missing.\n# Conclusion\nDone.",
        "report_status": "success",
        "missing_sections": ["Prediction"],
        "prepared_data": {
            "data_understanding": "ok",
            "data_processing": {"done": True},
            "analytics": {"analysis_results": {}},
            "prediction": {"prediction_results": {"task_type": "regression"}},
            "visualization": {"chart_count": 1},
            "research": {"sources": []},
        },
    }
    res_false = evaluate_reporting(falsely_missing)
    failed_false = {c.name for c in res_false.checks if not c.passed}
    assert "missing_sections_consistent_with_data" in failed_false

    # Legitimate ReportingAgent format: "Data Processing (invalid output)" with empty dict {}.
    valid_invalid_dp = {
        "report": "# Executive Summary\nPartial report.\nData Processing was unavailable.\n# Limitations\nLimited data.",
        "report_status": "success",
        "missing_sections": ["Data Processing (invalid output)"],
        "prepared_data": {
            "data_understanding": "ok",
            "data_processing": {},
            "analytics": {"analysis_results": {}},
            "prediction": {"prediction_results": {}},
            "visualization": {"chart_count": 1},
            "research": {"sources": []},
        },
    }
    res_ok = evaluate_reporting(valid_invalid_dp)
    assert "missing_sections_consistent_with_data" not in {
        c.name for c in res_ok.checks if not c.passed
    }


def test_text_has_section_reduces_prose_false_positives():
    prose_only = (
        "This dataset looks clean overall. I gave a brief overview in my notes, "
        "checked the columns, considered data types, and mentioned a few recommendations "
        "during our meeting without formatting any actual headings or sections."
    )
    assert text_has_section(prose_only, ("dataset overview", "overview")) is False
    assert text_has_section(prose_only, ("data types", "dtype")) is False
    assert text_has_section(prose_only, ("recommendation",)) is False

    # Valid headings and labeled lines must still match.
    assert text_has_section("## 1. Dataset Overview\nDetails.", ("dataset overview",)) is True
    assert text_has_section("1. Data Types: float and int.", ("data types",)) is True
    assert text_has_section("**Recommendations**\nClean missing values.", ("recommendation",)) is True
    assert text_has_section("Executive Summary\nAll results summarized.", ("executive summary",)) is True

    # Disclosure prose mode matches body text explicitly when heading_only=False.
    assert text_has_section("Note: Research was unavailable.", ("unavailable",), heading_only=False) is True
