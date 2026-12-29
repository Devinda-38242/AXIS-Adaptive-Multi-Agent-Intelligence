"""Deterministic Python-based evaluators for all seven AXIS specialised agents."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.evaluation.helpers import (
    build_evaluation_result,
    is_finite_number,
    text_has_section,
)
from app.evaluation.models import (
    AgentEvaluationResult,
    CheckCategory,
    CheckResult,
)

# ---------------------------------------------------------------------------
# 1. Data Understanding Agent
# ---------------------------------------------------------------------------

_DU_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("section_dataset_overview", ("dataset overview", "overview")),
    ("section_column_understanding", ("column understanding", "columns")),
    ("section_data_types", ("data types", "dtype")),
    ("section_data_quality", ("data quality", "missing value", "quality observation")),
    ("section_analysis_opportunities", ("analysis opportunit", "opportunities")),
    ("section_recommendations", ("recommendation", "data processing")),
)


def evaluate_data_understanding(
    output: Any,
    *,
    min_length: int = 80,
) -> AgentEvaluationResult:
    """Evaluate DataUnderstandingAgent output (expected non-empty structured string)."""

    checks: list[CheckResult] = []
    is_valid_str = isinstance(output, str) and bool(output.strip())
    checks.append(
        CheckResult(
            name="output_available",
            passed=is_valid_str,
            category=CheckCategory.DETERMINISTIC,
            message=(
                "Output is a non-empty string."
                if is_valid_str
                else "Output is missing, not a string, or empty."
            ),
            expected="non-empty str",
            actual=type(output).__name__ if not isinstance(output, str) else f"len={len(output.strip())}",
        )
    )

    text = output.strip() if isinstance(output, str) else ""
    checks.append(
        CheckResult(
            name="response_completeness_length",
            passed=len(text) >= min_length,
            category=CheckCategory.DETERMINISTIC,
            message=(
                f"Response meets minimum length ({len(text)} >= {min_length})."
                if len(text) >= min_length
                else f"Response is shorter than minimum length ({len(text)} < {min_length})."
            ),
            expected=f">= {min_length} chars",
            actual=len(text),
        )
    )

    sections_found: list[str] = []
    for check_name, keywords in _DU_SECTIONS:
        found = text_has_section(text, keywords)
        if found:
            sections_found.append(check_name)
        checks.append(
            CheckResult(
                name=check_name,
                passed=found,
                category=CheckCategory.QUALITATIVE_TEXT,
                message=(
                    f"Required section present ({keywords[0]})."
                    if found
                    else f"Required section missing ({keywords[0]})."
                ),
                expected=keywords[0],
                actual="present" if found else "missing",
            )
        )

    return build_evaluation_result(
        "data_understanding",
        checks,
        details={
            "response_length": len(text),
            "sections_found": len(sections_found),
            "sections_expected": len(_DU_SECTIONS),
        },
    )


# ---------------------------------------------------------------------------
# 2. Data Processing Agent
# ---------------------------------------------------------------------------


def _extract_missing_total(inspection: dict[str, Any] | None) -> int | None:
    if not isinstance(inspection, dict):
        return None
    missing = inspection.get("missing_values")
    if isinstance(missing, dict):
        if all(is_finite_number(v) for v in missing.values()):
            return int(sum(missing.values()))
        return None
    if is_finite_number(missing):
        return int(missing)
    if is_finite_number(inspection.get("total_missing_values")):
        return int(inspection["total_missing_values"])
    return None


def _extract_duplicate_count(inspection: dict[str, Any] | None) -> int | None:
    if not isinstance(inspection, dict):
        return None
    for key in ("duplicate_rows", "duplicates", "duplicate_count"):
        val = inspection.get(key)
        if is_finite_number(val):
            return int(val)
    return None


def _extract_shape(inspection: dict[str, Any] | None) -> tuple[int | None, int | None]:
    if not isinstance(inspection, dict):
        return None, None
    shape = inspection.get("shape")
    if isinstance(shape, (list, tuple)) and len(shape) == 2:
        r, c = shape
        if is_finite_number(r) and is_finite_number(c):
            return int(r), int(c)
    rows = inspection.get("rows")
    cols = inspection.get("columns")
    if isinstance(cols, list):
        cols = len(cols)
    return (
        int(rows) if is_finite_number(rows) else None,
        int(cols) if is_finite_number(cols) else None,
    )


def evaluate_data_processing(
    output: Any,
    *,
    original_df: pd.DataFrame | None = None,
) -> AgentEvaluationResult:
    """
    Evaluate DataProcessingAgent output: (processed_df, processing_report) tuple
    or processing_report dict.
    """

    checks: list[CheckResult] = []
    processed_df: pd.DataFrame | None = None
    report: dict[str, Any] | None = None

    if isinstance(output, tuple) and len(output) == 2:
        if isinstance(output[0], pd.DataFrame):
            processed_df = output[0]
        if isinstance(output[1], dict):
            report = output[1]
    elif isinstance(output, dict):
        report = output

    has_report = isinstance(report, dict) and bool(report)
    checks.append(
        CheckResult(
            name="report_available",
            passed=has_report,
            category=CheckCategory.DETERMINISTIC,
            message="Processing report is a non-empty dictionary." if has_report else "Processing report missing or invalid.",
        )
    )

    if not has_report:
        return build_evaluation_result("data_processing", checks, details={"valid_output": False})

    orig_insp = report.get("original_inspection")
    proc_insp = report.get("processed_inspection")

    has_inspections = isinstance(orig_insp, dict) and isinstance(proc_insp, dict)
    checks.append(
        CheckResult(
            name="inspections_present",
            passed=has_inspections,
            category=CheckCategory.DETERMINISTIC,
            message=(
                "Both original and processed inspections are present."
                if has_inspections
                else "Missing original_inspection or processed_inspection."
            ),
        )
    )

    orig_rows, orig_cols = _extract_shape(orig_insp)
    proc_rows, proc_cols = _extract_shape(proc_insp)

    if original_df is not None and orig_rows is not None and orig_cols is not None:
        shape_matches_orig = (orig_rows == len(original_df) and orig_cols == len(original_df.columns))
        checks.append(
            CheckResult(
                name="original_shape_matches_input",
                passed=shape_matches_orig,
                category=CheckCategory.DETERMINISTIC,
                message=(
                    "original_inspection shape matches input DataFrame."
                    if shape_matches_orig
                    else "original_inspection shape differs from input DataFrame."
                ),
                expected=(len(original_df), len(original_df.columns)),
                actual=(orig_rows, orig_cols),
            )
        )

    if processed_df is not None and proc_rows is not None and proc_cols is not None:
        shape_matches_proc = (proc_rows == len(processed_df) and proc_cols == len(processed_df.columns))
        checks.append(
            CheckResult(
                name="processed_shape_matches_dataframe",
                passed=shape_matches_proc,
                category=CheckCategory.DETERMINISTIC,
                message=(
                    "processed_inspection shape matches returned DataFrame."
                    if shape_matches_proc
                    else "processed_inspection shape differs from returned DataFrame."
                ),
                expected=(len(processed_df), len(processed_df.columns)),
                actual=(proc_rows, proc_cols),
            )
        )

    # Row change consistency with duplicate removal.
    removed_dups = report.get("duplicates_removed", 0)
    if orig_rows is not None and proc_rows is not None:
        row_delta = orig_rows - proc_rows
        dups_consistent = (
            is_finite_number(removed_dups)
            and int(removed_dups) >= 0
            and row_delta >= int(removed_dups)
        )
        checks.append(
            CheckResult(
                name="row_and_duplicate_consistency",
                passed=dups_consistent,
                category=CheckCategory.DETERMINISTIC,
                message=(
                    "Row count reduction is consistent with duplicates_removed."
                    if dups_consistent
                    else "Row count change is inconsistent with duplicates_removed."
                ),
                expected=f"row_delta >= duplicates_removed ({removed_dups})",
                actual=f"orig={orig_rows}, proc={proc_rows}, delta={row_delta}",
            )
        )

    # Column consistency.
    if orig_cols is not None and proc_cols is not None:
        checks.append(
            CheckResult(
                name="column_count_valid",
                passed=proc_cols >= 0 and orig_cols >= 0,
                category=CheckCategory.DETERMINISTIC,
                message="Column counts are valid non-negative integers.",
                actual={"original_cols": orig_cols, "processed_cols": proc_cols},
            )
        )

    # Missing value change consistency.
    orig_missing = _extract_missing_total(orig_insp)
    proc_missing = _extract_missing_total(proc_insp)
    if orig_missing is not None and proc_missing is not None:
        checks.append(
            CheckResult(
                name="missing_value_tracking_valid",
                passed=orig_missing >= 0 and proc_missing >= 0,
                category=CheckCategory.DETERMINISTIC,
                message="Original and processed missing-value totals are valid non-negative integers.",
                actual={"original_missing": orig_missing, "processed_missing": proc_missing},
            )
        )

    # Processed duplicate check if duplicate removal reported.
    proc_dups = _extract_duplicate_count(proc_insp)
    if is_finite_number(removed_dups) and int(removed_dups) > 0 and proc_dups is not None:
        checks.append(
            CheckResult(
                name="duplicates_removed_verified",
                passed=proc_dups == 0,
                category=CheckCategory.DETERMINISTIC,
                message=(
                    "No duplicate rows remain after removal."
                    if proc_dups == 0
                    else f"{proc_dups} duplicate rows remain after reported removal."
                ),
                expected=0,
                actual=proc_dups,
            )
        )

    explanation = report.get("explanation")
    has_explanation = (
        isinstance(explanation, str)
        and bool(explanation.strip())
        and "explanation was unavailable" not in explanation.lower()
    )
    checks.append(
        CheckResult(
            name="explanation_available",
            passed=has_explanation,
            category=CheckCategory.QUALITATIVE_TEXT,
            message=(
                "Processing explanation is available."
                if has_explanation
                else "Processing explanation is missing or fell back to unavailable."
            ),
        )
    )

    return build_evaluation_result(
        "data_processing",
        checks,
        details={
            "original_rows": orig_rows,
            "processed_rows": proc_rows,
            "original_cols": orig_cols,
            "processed_cols": proc_cols,
            "duplicates_removed": removed_dups,
            "original_missing": orig_missing,
            "processed_missing": proc_missing,
        },
    )


# ---------------------------------------------------------------------------
# 3. Analytics Agent
# ---------------------------------------------------------------------------


def _find_non_finite_numbers(obj: Any, path: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, (bool, np.bool_)):
        return bad
    if isinstance(obj, (int, float, np.integer, np.floating)):
        if not is_finite_number(obj):
            bad.append(path or "root")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_find_non_finite_numbers(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            bad.extend(_find_non_finite_numbers(item, f"{path}[{idx}]"))
    return bad


def _check_correlation_bounds(corr_section: Any) -> list[str]:
    """
    Validate every correlation matrix entry:
    - Legitimate None values are permitted (e.g., constant columns).
    - Non-None values must be finite real numbers within [-1.0, 1.0].
    - Strings, booleans, dicts, NaN, and Infinity are reported as violations.
    """

    violations: list[str] = []
    if not isinstance(corr_section, dict):
        return violations
    matrix = corr_section.get("correlation_matrix")
    if isinstance(matrix, dict):
        for col_a, row in matrix.items():
            if not isinstance(row, dict):
                violations.append(f"{col_a}: row is not a dict")
                continue
            for col_b, val in row.items():
                if val is None:
                    continue
                if not is_finite_number(val):
                    violations.append(f"{col_a}:{col_b}={val!r} (invalid/non-finite)")
                elif not (-1.0001 <= float(val) <= 1.0001):
                    violations.append(f"{col_a}:{col_b}={val} (out of range)")
    return violations


def evaluate_analytics(
    output: Any,
    *,
    expect_group_analysis: bool = False,
) -> AgentEvaluationResult:
    """Evaluate AnalyticsAgent output dict."""

    checks: list[CheckResult] = []
    is_dict = isinstance(output, dict) and isinstance(output.get("analysis_results"), dict)
    checks.append(
        CheckResult(
            name="analysis_results_available",
            passed=is_dict,
            category=CheckCategory.DETERMINISTIC,
            message=(
                "analysis_results dictionary is present."
                if is_dict
                else "Output or analysis_results is missing/invalid."
            ),
        )
    )
    if not is_dict:
        return build_evaluation_result("analytics", checks, details={"valid_output": False})

    ar = output["analysis_results"]
    for key in (
        "dataset_overview",
        "descriptive_statistics",
        "correlation_analysis",
        "distribution_analysis",
    ):
        present = isinstance(ar.get(key), dict) and bool(ar.get(key))
        checks.append(
            CheckResult(
                name=f"section_{key}",
                passed=present,
                category=CheckCategory.DETERMINISTIC,
                message=f"'{key}' is present and non-empty." if present else f"'{key}' is missing or empty.",
            )
        )

    non_finite_paths = _find_non_finite_numbers(ar)
    checks.append(
        CheckResult(
            name="numerical_finiteness",
            passed=len(non_finite_paths) == 0,
            category=CheckCategory.DETERMINISTIC,
            message=(
                "All numeric statistics are finite."
                if not non_finite_paths
                else f"Non-finite values detected at: {', '.join(non_finite_paths[:5])}."
            ),
            expected=[],
            actual=non_finite_paths[:5],
        )
    )

    corr_violations = _check_correlation_bounds(ar.get("correlation_analysis"))
    checks.append(
        CheckResult(
            name="correlation_bounds_valid",
            passed=len(corr_violations) == 0,
            category=CheckCategory.DETERMINISTIC,
            message=(
                "Correlation values are within [-1, 1]."
                if not corr_violations
                else f"Out-of-range correlations: {corr_violations[:5]}"
            ),
            expected="[-1.0, 1.0]",
            actual=corr_violations[:5],
        )
    )

    if expect_group_analysis:
        group_present = isinstance(ar.get("group_analysis"), dict) and bool(ar.get("group_analysis"))
        checks.append(
            CheckResult(
                name="group_analysis_present",
                passed=group_present,
                category=CheckCategory.DETERMINISTIC,
                message=(
                    "Requested group_analysis is present."
                    if group_present
                    else "Requested group_analysis is missing or empty."
                ),
            )
        )

    explanation = output.get("explanation")
    exp_status = output.get("explanation_status")
    status_consistent = (
        (exp_status == "success" and isinstance(explanation, str) and bool(explanation.strip()))
        or (exp_status == "unavailable" and explanation is None)
    )
    checks.append(
        CheckResult(
            name="explanation_status_consistent",
            passed=status_consistent,
            category=CheckCategory.DETERMINISTIC,
            message="explanation_status matches explanation content." if status_consistent else "explanation_status contradicts explanation value.",
            expected="consistent status/text",
            actual=exp_status,
        )
    )
    checks.append(
        CheckResult(
            name="explanation_available",
            passed=isinstance(explanation, str) and bool(explanation.strip()),
            category=CheckCategory.QUALITATIVE_TEXT,
            message="AI explanation is present." if isinstance(explanation, str) and explanation.strip() else "AI explanation is unavailable.",
        )
    )

    return build_evaluation_result(
        "analytics",
        checks,
        details={
            "non_finite_count": len(non_finite_paths),
            "correlation_violations": len(corr_violations),
            "explanation_status": exp_status,
        },
    )


# ---------------------------------------------------------------------------
# 4. Prediction Agent
# ---------------------------------------------------------------------------


def evaluate_prediction(
    output: Any,
    *,
    expected_task_type: str | None = None,
) -> AgentEvaluationResult:
    """Evaluate PredictionAgent output dict for regression or classification."""

    checks: list[CheckResult] = []
    valid_container = isinstance(output, dict) and isinstance(output.get("prediction_results"), dict)
    checks.append(
        CheckResult(
            name="prediction_results_available",
            passed=valid_container,
            category=CheckCategory.DETERMINISTIC,
            message="prediction_results dictionary is present." if valid_container else "Output or prediction_results missing/invalid.",
        )
    )
    if not valid_container:
        return build_evaluation_result("prediction", checks, details={"valid_output": False})

    pr = output["prediction_results"]
    task_type = pr.get("task_type") or expected_task_type
    task_valid = task_type in {"regression", "classification"}
    checks.append(
        CheckResult(
            name="task_type_valid",
            passed=task_valid,
            category=CheckCategory.DETERMINISTIC,
            message=f"Valid task_type: {task_type}." if task_valid else f"Invalid/missing task_type: {task_type}.",
            expected="regression or classification",
            actual=task_type,
        )
    )

    metrics = pr.get("metrics") if isinstance(pr.get("metrics"), dict) else pr
    if task_type == "regression":
        mae = metrics.get("mae")
        rmse = metrics.get("rmse")
        r2 = metrics.get("r2_score", metrics.get("r2"))

        has_metrics = all(is_finite_number(v) for v in (mae, rmse, r2))
        checks.append(
            CheckResult(
                name="regression_metrics_finite",
                passed=has_metrics,
                category=CheckCategory.DETERMINISTIC,
                message="MAE, RMSE, and R² are finite numbers." if has_metrics else "One or more regression metrics are missing or non-finite.",
                actual={"mae": mae, "rmse": rmse, "r2": r2},
            )
        )
        if is_finite_number(mae) and is_finite_number(rmse):
            err_consistent = float(mae) >= 0 and float(rmse) >= 0 and float(rmse) + 1e-9 >= float(mae)
            checks.append(
                CheckResult(
                    name="regression_error_consistency",
                    passed=err_consistent,
                    category=CheckCategory.DETERMINISTIC,
                    message="RMSE >= MAE >= 0 holds." if err_consistent else "Regression error inequality RMSE >= MAE >= 0 violated.",
                    actual={"mae": mae, "rmse": rmse},
                )
            )
    elif task_type == "classification":
        bounded_keys = ("accuracy", "precision", "recall", "f1_score")
        values = {k: metrics.get(k) for k in bounded_keys if k in metrics}
        has_accuracy = "accuracy" in values
        all_bounded = has_accuracy and all(
            is_finite_number(v) and 0.0 <= float(v) <= 1.0 for v in values.values()
        )
        checks.append(
            CheckResult(
                name="classification_metrics_valid",
                passed=all_bounded,
                category=CheckCategory.DETERMINISTIC,
                message="Classification metrics are finite and within [0, 1]." if all_bounded else "Classification metrics missing, non-finite, or outside [0, 1].",
                actual=values,
            )
        )
        cm = pr.get("confusion_matrix", metrics.get("confusion_matrix"))
        if cm is not None:
            cm_valid = (
                isinstance(cm, list)
                and len(cm) > 0
                and all(
                    isinstance(row, list)
                    and len(row) == len(cm)
                    and all(isinstance(cell, int) and not isinstance(cell, bool) and cell >= 0 for cell in row)
                    for row in cm
                )
            )
            checks.append(
                CheckResult(
                    name="confusion_matrix_valid",
                    passed=cm_valid,
                    category=CheckCategory.DETERMINISTIC,
                    message="Confusion matrix is square with non-negative integer counts." if cm_valid else "Confusion matrix structure or values invalid.",
                )
            )

    preds = pr.get("predictions")
    if preds is not None:
        preds_valid = isinstance(preds, list) and len(preds) > 0
        checks.append(
            CheckResult(
                name="predictions_non_empty",
                passed=preds_valid,
                category=CheckCategory.DETERMINISTIC,
                message="Predictions list is non-empty." if preds_valid else "Predictions list is empty or invalid.",
                actual=len(preds) if isinstance(preds, list) else type(preds).__name__,
            )
        )
        actuals = pr.get("actual_values")
        if isinstance(actuals, list) and isinstance(preds, list):
            checks.append(
                CheckResult(
                    name="predictions_match_actuals_length",
                    passed=len(preds) == len(actuals),
                    category=CheckCategory.DETERMINISTIC,
                    message="Predictions length matches actual_values length." if len(preds) == len(actuals) else "Predictions length does not match actual_values length.",
                    expected=len(actuals),
                    actual=len(preds),
                )
            )

    explanation = output.get("explanation")
    exp_status = output.get("explanation_status")
    status_ok = (
        (exp_status == "success" and isinstance(explanation, str) and bool(explanation.strip()))
        or (exp_status == "unavailable" and explanation is None)
    )
    checks.append(
        CheckResult(
            name="explanation_status_consistent",
            passed=status_ok,
            category=CheckCategory.DETERMINISTIC,
            message="explanation_status matches explanation content." if status_ok else "explanation_status contradicts explanation value.",
        )
    )
    checks.append(
        CheckResult(
            name="explanation_available",
            passed=isinstance(explanation, str) and bool(explanation.strip()),
            category=CheckCategory.QUALITATIVE_TEXT,
            message="Model interpretation explanation is available." if isinstance(explanation, str) and explanation.strip() else "Model interpretation explanation is unavailable.",
        )
    )

    return build_evaluation_result(
        "prediction",
        checks,
        details={
            "task_type": task_type,
            "model_present": output.get("model") is not None,
            "explanation_status": exp_status,
        },
    )


# ---------------------------------------------------------------------------
# 5. Visualization Agent
# ---------------------------------------------------------------------------


def evaluate_visualization(
    output: Any,
    *,
    requested_count: int | None = None,
) -> AgentEvaluationResult:
    """Evaluate VisualizationAgent output dict."""

    checks: list[CheckResult] = []
    valid = isinstance(output, dict) and isinstance(output.get("charts"), list)
    checks.append(
        CheckResult(
            name="output_structure_valid",
            passed=valid,
            category=CheckCategory.DETERMINISTIC,
            message="Visualization output contains a charts list." if valid else "Visualization output or charts list missing/invalid.",
        )
    )
    if not valid:
        return build_evaluation_result("visualization", checks, details={"valid_output": False})

    charts = output["charts"]
    chart_count = output.get("chart_count")
    chart_errors = output.get("chart_errors", [])

    checks.append(
        CheckResult(
            name="chart_count_consistent",
            passed=chart_count == len(charts),
            category=CheckCategory.DETERMINISTIC,
            message="chart_count matches len(charts)." if chart_count == len(charts) else "chart_count does not match len(charts).",
            expected=len(charts),
            actual=chart_count,
        )
    )

    errors_valid = isinstance(chart_errors, list)
    checks.append(
        CheckResult(
            name="chart_errors_list_valid",
            passed=errors_valid,
            category=CheckCategory.DETERMINISTIC,
            message="chart_errors is a list." if errors_valid else "chart_errors is not a list.",
        )
    )

    if requested_count is not None and errors_valid:
        accounted = len(charts) + len(chart_errors)
        checks.append(
            CheckResult(
                name="requested_vs_generated_accounted",
                passed=accounted == requested_count,
                category=CheckCategory.DETERMINISTIC,
                message=(
                    "All requested charts are accounted for (generated + errors)."
                    if accounted == requested_count
                    else "Requested chart count does not match generated + errors."
                ),
                expected=requested_count,
                actual=accounted,
            )
        )

    figures_valid = True
    for chart in charts:
        if not isinstance(chart, dict):
            figures_valid = False
            break
        fig = chart.get("figure")
        if (
            not isinstance(fig, dict)
            or not isinstance(fig.get("data"), list)
            or len(fig["data"]) == 0
            or not all(isinstance(tr, dict) and bool(tr.get("type")) for tr in fig["data"])
            or not isinstance(fig.get("layout", {}), dict)
        ):
            figures_valid = False
            break

    checks.append(
        CheckResult(
            name="figure_structure_valid",
            passed=figures_valid,
            category=CheckCategory.DETERMINISTIC,
            message="All chart figures have valid Plotly data/layout structures." if figures_valid else "One or more charts have invalid Plotly figure structures.",
            actual=len(charts),
        )
    )

    if len(charts) > 0:
        has_exp = isinstance(output.get("explanation"), str) and bool(output["explanation"].strip())
        checks.append(
            CheckResult(
                name="explanation_available",
                passed=has_exp,
                category=CheckCategory.QUALITATIVE_TEXT,
                message="Visualization explanation is available." if has_exp else "Visualization explanation is unavailable.",
            )
        )

    return build_evaluation_result(
        "visualization",
        checks,
        details={
            "generated_count": len(charts),
            "error_count": len(chart_errors) if errors_valid else None,
            "requested_count": requested_count,
        },
    )


# ---------------------------------------------------------------------------
# 6. Research Agent
# ---------------------------------------------------------------------------


def _has_non_empty_text(value: Any) -> bool:
    """Return True when value is a string containing non-whitespace characters."""

    return isinstance(value, str) and bool(value.strip())


def evaluate_research(output: Any) -> AgentEvaluationResult:
    """Evaluate ResearchAgent output dict."""

    checks: list[CheckResult] = []
    valid = isinstance(output, dict)
    checks.append(
        CheckResult(
            name="output_available",
            passed=valid,
            category=CheckCategory.DETERMINISTIC,
            message="Research output is a dictionary." if valid else "Research output missing or invalid.",
        )
    )
    if not valid:
        return build_evaluation_result("research", checks, details={"valid_output": False})

    sources = output.get("sources")
    doc_sources = output.get("document_sources", [])
    sources_valid = isinstance(sources, list)
    docs_valid = isinstance(doc_sources, list)

    checks.append(
        CheckResult(
            name="query_present",
            passed=isinstance(output.get("query"), str) and bool(output["query"].strip()),
            category=CheckCategory.DETERMINISTIC,
            message="Research query is present." if isinstance(output.get("query"), str) and output["query"].strip() else "Research query missing.",
        )
    )
    checks.append(
        CheckResult(
            name="source_count_consistent",
            passed=sources_valid and output.get("source_count") == len(sources),
            category=CheckCategory.DETERMINISTIC,
            message="source_count matches len(sources)." if sources_valid and output.get("source_count") == len(sources) else "source_count does not match len(sources).",
            expected=len(sources) if sources_valid else "list",
            actual=output.get("source_count"),
        )
    )
    checks.append(
        CheckResult(
            name="document_source_count_consistent",
            passed=docs_valid and output.get("document_source_count", 0) == len(doc_sources),
            category=CheckCategory.DETERMINISTIC,
            message="document_source_count matches len(document_sources)." if docs_valid and output.get("document_source_count", 0) == len(doc_sources) else "document_source_count inconsistent.",
        )
    )

    if sources_valid and sources:
        metadata_complete = all(
            isinstance(s, dict)
            and _has_non_empty_text(s.get("title"))
            and any(_has_non_empty_text(s.get(k)) for k in ("doi", "url", "provider"))
            for s in sources
        )
        checks.append(
            CheckResult(
                name="source_metadata_complete",
                passed=metadata_complete,
                category=CheckCategory.DETERMINISTIC,
                message="All academic sources contain non-empty title and provenance (doi/url/provider)." if metadata_complete else "One or more sources lack non-empty title or provenance metadata.",
            )
        )

    has_evidence = (sources_valid and len(sources) > 0) or (docs_valid and len(doc_sources) > 0)
    synth_status = output.get("synthesis_status")
    summary = output.get("research_summary", "")

    if synth_status == "success":
        status_ok = has_evidence and isinstance(summary, str) and bool(summary.strip())
    elif not has_evidence:
        status_ok = synth_status in {"unavailable", "not_attempted"}
    else:
        status_ok = synth_status in {"unavailable", "error", "not_attempted"}

    checks.append(
        CheckResult(
            name="synthesis_status_consistent",
            passed=status_ok,
            category=CheckCategory.DETERMINISTIC,
            message="synthesis_status is consistent with evidence and summary." if status_ok else f"synthesis_status '{synth_status}' is inconsistent with evidence/summary.",
            actual={"synthesis_status": synth_status, "has_evidence": has_evidence},
        )
    )

    checks.append(
        CheckResult(
            name="research_summary_available",
            passed=isinstance(summary, str) and bool(summary.strip()),
            category=CheckCategory.QUALITATIVE_TEXT,
            message="Research summary is present." if isinstance(summary, str) and summary.strip() else "Research summary is empty or unavailable.",
        )
    )

    return build_evaluation_result(
        "research",
        checks,
        details={
            "source_count": len(sources) if sources_valid else 0,
            "document_source_count": len(doc_sources) if docs_valid else 0,
            "search_status": output.get("search_status"),
            "synthesis_status": synth_status,
        },
    )


# ---------------------------------------------------------------------------
# 7. Reporting Agent
# ---------------------------------------------------------------------------

_SECTION_TO_AGENT_KEY: dict[str, str] = {
    "Data Understanding": "data_understanding",
    "Data Processing": "data_processing",
    "Analytics": "analytics",
    "Prediction": "prediction",
    "Visualization": "visualization",
    "Research": "research",
}


def evaluate_reporting(output: Any) -> AgentEvaluationResult:
    """Evaluate ReportingAgent output dict."""

    checks: list[CheckResult] = []
    valid = isinstance(output, dict)
    checks.append(
        CheckResult(
            name="output_available",
            passed=valid,
            category=CheckCategory.DETERMINISTIC,
            message="Reporting output is a dictionary." if valid else "Reporting output missing or invalid.",
        )
    )
    if not valid:
        return build_evaluation_result("reporting", checks, details={"valid_output": False})

    report = output.get("report", "")
    status = output.get("report_status")
    missing_sections = output.get("missing_sections")
    prepared_data = output.get("prepared_data")

    checks.append(
        CheckResult(
            name="report_status_valid",
            passed=status in {"success", "unavailable", "error", "not_attempted"},
            category=CheckCategory.DETERMINISTIC,
            message=f"Valid report_status: {status}." if status in {"success", "unavailable", "error", "not_attempted"} else f"Invalid report_status: {status}.",
        )
    )

    status_consistent = (
        (status == "success" and isinstance(report, str) and bool(report.strip()))
        or (status != "success" and (not isinstance(report, str) or not report.strip()))
    )
    checks.append(
        CheckResult(
            name="report_status_consistent",
            passed=status_consistent,
            category=CheckCategory.DETERMINISTIC,
            message="report_status matches report text availability." if status_consistent else "report_status contradicts report text.",
        )
    )

    missing_valid = isinstance(missing_sections, list)
    checks.append(
        CheckResult(
            name="missing_sections_list_valid",
            passed=missing_valid,
            category=CheckCategory.DETERMINISTIC,
            message="missing_sections is a list." if missing_valid else "missing_sections is not a list.",
        )
    )

    if missing_valid and isinstance(prepared_data, dict):
        unlisted_missing: list[str] = []
        falsely_marked_missing: list[str] = []

        for label, key in _SECTION_TO_AGENT_KEY.items():
            val = prepared_data.get(key)
            is_unavailable = (
                val is None
                or (isinstance(val, dict) and not val)
                or (isinstance(val, str) and not val.strip())
            )
            listed_missing = any(str(item).startswith(label) for item in missing_sections)

            # Direction 1: unavailable in prepared_data must be listed in missing_sections.
            if is_unavailable and not listed_missing:
                unlisted_missing.append(label)

            # Direction 2: listed in missing_sections must actually be unavailable in prepared_data.
            if listed_missing and not is_unavailable:
                falsely_marked_missing.append(label)

        consistent_missing = not unlisted_missing and not falsely_marked_missing
        details_parts: list[str] = []
        if unlisted_missing:
            details_parts.append(f"unlisted unavailable: {unlisted_missing}")
        if falsely_marked_missing:
            details_parts.append(f"marked missing but present: {falsely_marked_missing}")

        checks.append(
            CheckResult(
                name="missing_sections_consistent_with_data",
                passed=consistent_missing,
                category=CheckCategory.DETERMINISTIC,
                message=(
                    "missing_sections matches unavailable entries in prepared_data in both directions."
                    if consistent_missing
                    else f"missing_sections inconsistency ({'; '.join(details_parts)})."
                ),
                expected="bidirectional match with prepared_data",
                actual={
                    "unlisted_missing": unlisted_missing,
                    "falsely_marked_missing": falsely_marked_missing,
                },
            )
        )

    if isinstance(report, str) and report.strip():
        checks.append(
            CheckResult(
                name="section_executive_summary",
                passed=text_has_section(report, ("executive summary", "summary")),
                category=CheckCategory.QUALITATIVE_TEXT,
                message="Report contains an Executive Summary section.",
            )
        )
        checks.append(
            CheckResult(
                name="section_limitations_or_recommendations",
                passed=text_has_section(report, ("limitation", "recommendation", "conclusion")),
                category=CheckCategory.QUALITATIVE_TEXT,
                message="Report contains limitations, recommendations, or conclusion.",
            )
        )
        if missing_valid and missing_sections:
            disclosed = text_has_section(
                report,
                ("missing", "unavailable", "not available", "not provided", "partial"),
                heading_only=False,
            )
            checks.append(
                CheckResult(
                    name="missing_sections_disclosed",
                    passed=disclosed,
                    category=CheckCategory.QUALITATIVE_TEXT,
                    message=(
                        "Report discloses missing or unavailable sections."
                        if disclosed
                        else "Report does not mention missing or unavailable sections."
                    ),
                )
            )

    return build_evaluation_result(
        "reporting",
        checks,
        details={
            "report_status": status,
            "missing_sections_count": len(missing_sections) if missing_valid else None,
            "report_length": len(report.strip()) if isinstance(report, str) else 0,
        },
    )
