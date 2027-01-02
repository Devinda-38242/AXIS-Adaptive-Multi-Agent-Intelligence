import json

import pandas as pd
import pytest

from app.services.datasets.intelligence_service import DatasetIntelligenceService


def test_inventory_analysis_calculates_supported_metrics_and_serializable_charts():
    source = pd.DataFrame(
        {
            "sku": ["A", "B", "C"],
            "stock_quantity": [8, 0, 5],
            "reorder_level": [4, 2, 3],
            "unit_cost": [3.0, 4.0, 2.0],
        }
    )
    before = source.copy(deep=True)

    result = DatasetIntelligenceService().analyze(source)

    assert result["dataset_type"] == "inventory"
    assert {kpi["key"] for kpi in result["kpis"]} >= {
        "stock_units",
        "zero_stock_rows",
        "low_stock_rows",
    }
    assert next(kpi for kpi in result["kpis"] if kpi["key"] == "stock_units")["value"] == 13
    assert next(kpi for kpi in result["kpis"] if kpi["key"] == "low_stock_rows")["value"] == 1
    assert result["unavailable_analyses"] == []
    assert result["charts"]
    json.dumps(result, allow_nan=False)
    pd.testing.assert_frame_equal(source, before)


def test_sales_analysis_reports_quality_and_does_not_claim_unknown_currency():
    source = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o2"],
            "revenue": [100.0, 150.0, 150.0],
            "profit": [20.0, 30.0, 30.0],
        }
    )

    result = DatasetIntelligenceService().analyze(source)

    assert result["dataset_type"] == "mixed_business"
    assert result["processing"]["rows_removed"] == 1
    assert result["profile"]["dataset_overview"]["duplicate_rows"] == 1
    revenue = next(kpi for kpi in result["kpis"] if kpi["key"] == "recorded_sales_total")
    assert revenue["value"] == 250.0
    assert revenue["unit"] == "dataset units"
    assert any("gross or net" in item["text"] for item in result["recommendations"])


def test_general_tabular_dataset_marks_domain_metrics_unavailable():
    result = DatasetIntelligenceService().analyze(
        pd.DataFrame({"segment": ["A", "B", "A"], "score": [1, 2, 3]})
    )

    assert result["dataset_type"] == "general_tabular"
    assert result["analytics"]["descriptive_statistics"]["numeric_statistics"]["score"]["mean"] == 2.0
    assert any(item["analysis"] == "Domain-specific KPIs" for item in result["unavailable_analyses"])


@pytest.mark.parametrize(
    "frame",
    [pd.DataFrame(), pd.DataFrame(columns=["value"]), pd.DataFrame([[1, 2]], columns=["x", "x"])],
)
def test_empty_or_ambiguous_dataset_fails_with_clear_validation(frame):
    with pytest.raises(ValueError):
        DatasetIntelligenceService().analyze(frame)


def test_inventory_without_threshold_reports_low_stock_analysis_unavailable():
    result = DatasetIntelligenceService().analyze(
        pd.DataFrame({"stock_quantity": [2, 7], "sku": ["a", "b"]})
    )
    assert any(
        item["analysis"] == "Low-stock risk"
        for item in result["unavailable_analyses"]
    )


def test_non_finite_and_missing_numeric_values_are_serialized_safely():
    result = DatasetIntelligenceService().analyze(
        pd.DataFrame({"value": [1.0, float("inf"), None], "group": ["A", "B", None]})
    )
    serialized = json.dumps(result, allow_nan=False)
    assert "Infinity" not in serialized
    profile = result["profile"]["column_profiles"]["value"]
    assert profile["missing_values"] == 1
    assert profile["non_finite_values"] == 1
