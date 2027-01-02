"""Deterministic business intelligence built on AXIS analytics tools."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

from app.agentic.tools.analytics_tools import (
    correlation_analysis,
    descriptive_statistics,
    distribution_analysis,
)
from app.agentic.tools.data_processing_tools import clean_dataset
from app.agentic.tools.dataset_profiling_tools import profile_dataset
from app.agentic.tools.visualization_tools import (
    create_bar_chart,
    create_correlation_heatmap,
    create_histogram,
)

MAX_CHART_ROWS = 2_000


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _normalise_column(column: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_")


def _numeric_total(df: pd.DataFrame, column: str) -> float | None:
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    values = values[np.isfinite(values)]
    return float(values.sum()) if not values.empty else None


class DatasetIntelligenceService:
    """Profile, assess, calculate, and visualize without an LLM dependency."""

    def analyze(self, source: pd.DataFrame) -> dict[str, Any]:
        if not isinstance(source, pd.DataFrame):
            raise TypeError("Dataset analysis requires a tabular dataset.")
        if source.empty or len(source.columns) == 0:
            raise ValueError("The dataset has no rows or columns to analyse.")
        if not source.columns.is_unique:
            raise ValueError("Dataset analysis requires unique column names.")

        # Work on an independent frame; the uploaded source remains unchanged.
        original_profile = profile_dataset(source)
        processed, processing_report = clean_dataset(
            source, remove_duplicates=True, missing_strategy="none"
        )
        non_finite_values = int(
            original_profile["dataset_overview"].get("non_finite_values", 0)
        )
        for column in processed.select_dtypes(include="number").columns:
            values = pd.to_numeric(processed[column], errors="coerce")
            processed[column] = values.where(np.isfinite(values), np.nan)
        processing_report["non_finite_values_treated_as_missing"] = non_finite_values
        profile = original_profile
        statistics = descriptive_statistics(processed)
        correlations = correlation_analysis(processed)
        distributions = distribution_analysis(processed)
        domain, signals = self._classify(processed.columns)
        kpis, unavailable = self._kpis(processed, signals)
        charts, chart_notes = self._charts(processed)
        findings = self._findings(original_profile, kpis)
        recommendations = self._recommendations(profile, signals, unavailable)

        return _json_safe(
            {
                "dataset_type": domain,
                "execution_mode": "deterministic",
                "profile": profile,
                "data_quality": profile["data_quality"],
                "processing": {
                    "method": "Removed exact duplicate rows and treated non-finite numeric values as missing in an analysis copy; source data was not modified.",
                    "source_modified": False,
                    "source_rows": len(source),
                    "analysed_rows": len(processed),
                    "rows_removed": int(processing_report["rows_removed"]),
                    "report": processing_report,
                },
                "analytics": {
                    "descriptive_statistics": statistics,
                    "correlation_analysis": correlations,
                    "distribution_analysis": distributions,
                },
                "kpis": kpis,
                "charts": charts,
                "chart_notes": chart_notes,
                "insights": findings,
                "recommendations": recommendations,
                "unavailable_analyses": unavailable,
                "ai_interpretation": None,
                "ai_status": "not_requested",
            }
        )

    @staticmethod
    def _classify(columns: Any) -> tuple[str, set[str]]:
        names = {_normalise_column(column) for column in columns}
        signals: set[str] = set()
        checks = {
            "inventory": r"(^|_)(stock|inventory|sku|quantity|qty|on_hand)(_|$)",
            "sales": r"(^|_)(sales|revenue|order|transaction|invoice)(_|$)",
            "financial": r"(^|_)(profit|cost|expense|balance|margin)(_|$)",
            "customer": r"(^|_)(customer|client|account)(_|$)",
        }
        for domain, pattern in checks.items():
            if any(re.search(pattern, name) for name in names):
                signals.add(domain)
        if "inventory" in signals and not signals.intersection({"sales", "customer"}):
            signals.discard("financial")
        if len(signals) > 1:
            return "mixed_business", signals
        if signals:
            return next(iter(signals)), signals
        return "general_tabular", signals

    @staticmethod
    def _kpis(
        df: pd.DataFrame, signals: set[str]
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        kpis: list[dict[str, Any]] = []
        unavailable: list[dict[str, str]] = []
        normalized = {_normalise_column(column): column for column in df.columns}
        numeric = set(df.select_dtypes(include="number").columns)

        def first_numeric(pattern: str) -> Any | None:
            return next(
                (
                    column
                    for name, column in normalized.items()
                    if column in numeric and re.search(pattern, name)
                ),
                None,
            )

        def add_total(key: str, label: str, column: Any) -> None:
            total = _numeric_total(df, column)
            if total is None:
                unavailable.append(
                    {"analysis": label, "reason": f"Column {column!s} has no usable numeric values."}
                )
                return
            kpis.append(
                {
                    "key": key,
                    "label": label,
                    "value": total,
                    "unit": "dataset units",
                    "formula": f"sum({column})",
                    "source_columns": [str(column)],
                    "evidence_type": "calculated",
                }
            )

        revenue = first_numeric(r"(^|_)(revenue|sales)(_|$)")
        amount = first_numeric(
            r"(^|_)(amount|total|transaction_amount|order_total)(_|$)"
        )
        profit = first_numeric(r"(^|_)(profit|net_income)(_|$)")
        cost = first_numeric(
            r"(^|_)(total_cost|cost_amount|expense|expenses|operating_expense)(_|$)"
        )
        stock = first_numeric(r"(^|_)(stock|quantity|qty|on_hand|available_units)(_|$)")
        threshold = first_numeric(
            r"(^|_)(reorder_level|reorder_point|min_stock|minimum_stock|stock_threshold)(_|$)"
        )
        customer = next(
            (
                column
                for name, column in normalized.items()
                if re.search(r"(^|_)(customer|client|account)_?(id|name)?($|_)", name)
            ),
            None,
        )

        if revenue is not None:
            add_total("recorded_sales_total", f"Total {revenue}", revenue)
            values = pd.to_numeric(df[revenue], errors="coerce").dropna()
            if not values.empty:
                kpis.append(
                    {
                        "key": "recorded_sales_average",
                        "label": f"Average {revenue} per row",
                        "value": float(values.mean()),
                        "unit": "dataset units",
                        "formula": f"mean({revenue})",
                        "source_columns": [str(revenue)],
                        "evidence_type": "calculated",
                    }
                )
        elif amount is not None and signals.intersection({"sales", "financial"}):
            add_total("recorded_amount_total", f"Total {amount}", amount)
        elif signals.intersection({"sales", "financial"}):
            unavailable.append(
                {
                    "analysis": "Sales or financial total",
                    "reason": "No numeric revenue, sales, amount, or total measure was detected.",
                }
            )

        if profit is not None:
            add_total("profit_total", f"Total {profit}", profit)
        elif "financial" in signals:
            unavailable.append(
                {"analysis": "Profit total", "reason": "No numeric profit column was detected."}
            )
        if cost is not None:
            add_total("cost_total", f"Total {cost}", cost)

        if stock is not None:
            add_total("stock_units", f"Total {stock}", stock)
            values = pd.to_numeric(df[stock], errors="coerce")
            kpis.append(
                {
                    "key": "zero_stock_rows",
                    "label": "Rows with zero stock",
                    "value": int((values == 0).sum()),
                    "unit": "rows",
                    "formula": f"count({stock} = 0)",
                    "source_columns": [str(stock)],
                    "evidence_type": "calculated",
                }
            )
            if threshold is not None:
                stock_values = pd.to_numeric(df[stock], errors="coerce")
                threshold_values = pd.to_numeric(df[threshold], errors="coerce")
                comparable = stock_values.notna() & threshold_values.notna()
                if comparable.any():
                    kpis.append(
                        {
                            "key": "low_stock_rows",
                            "label": "Rows at or below reorder threshold",
                            "value": int(
                                (stock_values[comparable] <= threshold_values[comparable]).sum()
                            ),
                            "unit": "rows",
                            "formula": f"count({stock} <= {threshold})",
                            "source_columns": [str(stock), str(threshold)],
                            "evidence_type": "calculated",
                        }
                    )
                else:
                    unavailable.append(
                        {
                            "analysis": "Low-stock risk",
                            "reason": "Stock and reorder threshold columns contain no comparable numeric values.",
                        }
                    )
            else:
                unavailable.append(
                    {
                        "analysis": "Low-stock risk",
                        "reason": "No numeric reorder point or minimum-stock threshold column was detected.",
                    }
                )
        elif "inventory" in signals:
            unavailable.append(
                {
                    "analysis": "Inventory quantity",
                    "reason": "No numeric stock or quantity column was detected.",
                }
            )

        if customer is not None:
            kpis.append(
                {
                    "key": "unique_customers",
                    "label": f"Unique {customer} values",
                    "value": int(df[customer].nunique(dropna=True)),
                    "unit": "entities",
                    "formula": f"nunique({customer})",
                    "source_columns": [str(customer)],
                    "evidence_type": "calculated",
                }
            )
        elif "customer" in signals:
            unavailable.append(
                {
                    "analysis": "Unique customers",
                    "reason": "A customer identifier column was not detected.",
                }
            )
        if not kpis:
            unavailable.append(
                {
                    "analysis": "Domain-specific KPIs",
                    "reason": "No recognized numeric business measures were available; general descriptive statistics are still provided.",
                }
            )
        return kpis, unavailable

    @staticmethod
    def _charts(df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[str]]:
        chart_df = df
        notes: list[str] = []
        if len(df) > MAX_CHART_ROWS:
            chart_df = df.sample(MAX_CHART_ROWS, random_state=42)
            notes.append(
                f"Charts use a deterministic sample of {MAX_CHART_ROWS:,} of {len(df):,} rows; summary statistics use all analysed rows."
            )

        charts: list[dict[str, Any]] = []
        numeric = list(chart_df.select_dtypes(include="number").columns[:3])
        categorical = [
            column
            for column in chart_df.select_dtypes(exclude="number").columns
            if 1 < chart_df[column].nunique(dropna=True) <= 30
        ][:1]

        def add_chart(label: str, factory: Any) -> None:
            try:
                charts.append(factory())
            except (ValueError, TypeError, KeyError):
                notes.append(
                    f"{label} visualisation was unavailable for the available values."
                )

        for column in numeric[:2]:
            add_chart(
                f"{column} distribution",
                lambda column=column: create_histogram(chart_df, str(column)),
            )
        for column in categorical:
            add_chart(
                f"{column} category counts",
                lambda column=column: create_bar_chart(chart_df, str(column)),
            )
        if len(numeric) >= 2:
            add_chart(
                "correlation heatmap",
                lambda: create_correlation_heatmap(
                    chart_df, [str(column) for column in numeric]
                ),
            )
        return _json_safe(charts), notes

    @staticmethod
    def _findings(
        profile: dict[str, Any], kpis: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        findings: list[dict[str, str]] = []
        overview = profile["dataset_overview"]
        if overview["duplicate_rows"]:
            findings.append(
                {
                    "kind": "calculated",
                    "title": "Duplicate rows detected",
                    "evidence": f"The source contains {overview['duplicate_rows']} exact duplicate rows.",
                }
            )
        if overview["total_missing_values"]:
            findings.append(
                {
                    "kind": "calculated",
                    "title": "Missing values need review",
                    "evidence": f"The source contains {overview['total_missing_values']} missing cells across its columns.",
                }
            )
        if overview.get("non_finite_values", 0):
            findings.append(
                {
                    "kind": "calculated",
                    "title": "Non-finite numeric values detected",
                    "evidence": f"The source contains {overview['non_finite_values']} infinite numeric values; these were treated as missing in the analysis copy.",
                }
            )
        for item in kpis[:6]:
            findings.append(
                {
                    "kind": "calculated",
                    "title": item["label"],
                    "evidence": f"Calculated {item['value']} using {item['formula']} from {', '.join(item['source_columns'])}.",
                }
            )
        if not findings:
            findings.append(
                {
                    "kind": "calculated",
                    "title": "No material quality issues found by the available checks",
                    "evidence": "The implemented checks found no duplicate rows or missing cells.",
                }
            )
        return findings

    @staticmethod
    def _recommendations(
        profile: dict[str, Any],
        signals: set[str],
        unavailable: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        recommendations = [
            {"kind": "recommendation", "text": text}
            for text in profile["data_quality"]["recommendations"]
        ]
        if "inventory" in signals:
            recommendations.append(
                {
                    "kind": "recommendation",
                    "text": "Add or verify reorder thresholds before interpreting stock risk; no threshold-based low-stock KPI is inferred without that field.",
                }
            )
        if "sales" in signals:
            recommendations.append(
                {
                    "kind": "recommendation",
                    "text": "Confirm whether each row represents a transaction and whether the detected sales measure is gross or net before using it for financial reporting.",
                }
            )
        if unavailable:
            recommendations.append(
                {
                    "kind": "recommendation",
                    "text": "Review the unavailable analyses and map the relevant source columns if those business metrics are required.",
                }
            )
        return recommendations
