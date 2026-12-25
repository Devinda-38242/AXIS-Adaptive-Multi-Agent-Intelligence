
import json
import copy

import pandas as pd
import pytest

from app.agentic.tools.visualization_tools import (
    create_histogram,
    create_bar_chart,
    create_scatter_plot,
    create_correlation_heatmap,
    create_box_plot,
    create_line_chart,
)


def create_sample_dataset() -> pd.DataFrame:
    """Create a sample dataset for visualization testing."""

    return pd.DataFrame({
        "student_id": list(range(1, 13)),
        "department": [
            "IT", "IT", "Business", "Business",
            "IT", "Business", "IT", "Business",
            "IT", "Business", "IT", "Business",
        ],
        "study_hours": [
            3.0, 5.0, 4.0, 7.0,
            6.0, 8.0, 4.5, 6.5,
            5.5, 7.5, 3.5, 8.5,
        ],
        "attendance": [
            70, 80, 75, 90,
            85, 95, 72, 88,
            82, 93, 76, 97,
        ],
        "exam_score": [
            60, 70, 65, 85,
            78, 92, 64, 83,
            74, 89, 62, 96,
        ],
        "semester": [
            1, 1, 1, 2,
            2, 2, 3, 3,
            3, 4, 4, 4,
        ],
    })


def validate_chart_result(
    result: dict,
    expected_chart_type: str,
) -> None:
    """Validate the common chart output structure."""

    assert isinstance(result, dict)
    assert result["chart_type"] == expected_chart_type
    assert isinstance(result["title"], str)
    assert isinstance(result["figure"], dict)

    figure = result["figure"]

    assert "data" in figure
    assert "layout" in figure
    assert isinstance(figure["data"], list)
    assert len(figure["data"]) > 0


def test_histogram() -> None:
    """Test histogram generation."""

    df = create_sample_dataset()

    result = create_histogram(
        df,
        column="exam_score",
        bins=8,
    )

    validate_chart_result(result, "histogram")

    assert result["figure"]["data"][0]["type"] == "histogram"

    print("Histogram test passed.")


def test_bar_chart() -> None:
    """Test categorical bar chart generation."""

    df = create_sample_dataset()

    result = create_bar_chart(
        df,
        x_column="department",
    )

    validate_chart_result(result, "bar")

    assert result["figure"]["data"][0]["type"] == "bar"

    print("Bar chart test passed.")


def test_aggregated_bar_chart() -> None:
    """Test grouped numerical aggregation."""

    df = create_sample_dataset()

    result = create_bar_chart(
        df,
        x_column="department",
        y_column="exam_score",
        aggregation="mean",
    )

    validate_chart_result(result, "bar")

    assert result["figure"]["data"][0]["type"] == "bar"

    print("Aggregated bar chart test passed.")


def test_scatter_plot() -> None:
    """Test scatter plot generation."""

    df = create_sample_dataset()

    result = create_scatter_plot(
        df,
        x_column="study_hours",
        y_column="exam_score",
        color_column="department",
    )

    validate_chart_result(result, "scatter")

    assert result["figure"]["data"][0]["type"] == "scatter"

    print("Scatter plot test passed.")


def test_correlation_heatmap() -> None:
    """Test correlation heatmap generation."""

    df = create_sample_dataset()

    result = create_correlation_heatmap(
        df,
        columns=[
            "study_hours",
            "attendance",
            "exam_score",
        ],
        method="pearson",
    )

    validate_chart_result(result, "heatmap")

    assert result["figure"]["data"][0]["type"] == "heatmap"

    print("Correlation heatmap test passed.")


def test_box_plot() -> None:
    """Test box plot generation."""

    df = create_sample_dataset()

    result = create_box_plot(
        df,
        column="exam_score",
        group_column="department",
    )

    validate_chart_result(result, "box")

    assert result["figure"]["data"][0]["type"] == "box"

    print("Box plot test passed.")


def test_line_chart() -> None:
    """Test line chart generation."""

    df = create_sample_dataset()

    result = create_line_chart(
        df,
        x_column="semester",
        y_column="exam_score",
        color_column="department",
    )

    validate_chart_result(result, "line")

    assert result["figure"]["data"][0]["type"] == "scatter"

    print("Line chart test passed.")


def test_invalid_column() -> None:
    """Test validation of missing columns."""

    df = create_sample_dataset()

    with pytest.raises(ValueError):
        create_histogram(
            df,
            column="unknown_column",
        )

    print("Invalid column test passed.")


def test_invalid_chart_parameters() -> None:
    """Test validation of unsupported parameters."""

    df = create_sample_dataset()

    with pytest.raises(ValueError):
        create_histogram(
            df,
            column="exam_score",
            bins=0,
        )

    with pytest.raises(ValueError):
        create_correlation_heatmap(
            df,
            method="invalid_method",
        )

    with pytest.raises(ValueError):
        create_bar_chart(
            df,
            x_column="department",
            y_column="exam_score",
            aggregation="invalid",
        )

    print("Invalid chart parameter tests passed.")


def test_empty_dataset() -> None:
    """Test rejection of empty datasets."""

    df = pd.DataFrame()

    with pytest.raises(ValueError):
        create_histogram(
            df,
            column="exam_score",
        )

    print("Empty dataset test passed.")


def test_non_numeric_column_validation() -> None:
    """Test numerical requirements for chart types."""

    df = create_sample_dataset()

    with pytest.raises(ValueError):
        create_histogram(
            df,
            column="department",
        )

    with pytest.raises(ValueError):
        create_scatter_plot(
            df,
            x_column="department",
            y_column="exam_score",
        )

    print("Numerical column validation tests passed.")


def test_original_dataset_preservation() -> None:
    """Ensure visualization tools do not modify the original data."""

    df = create_sample_dataset()
    original_df = copy.deepcopy(df)

    create_histogram(df, "exam_score")
    create_bar_chart(df, "department")
    create_scatter_plot(df, "study_hours", "exam_score")
    create_correlation_heatmap(
        df,
        ["study_hours", "attendance", "exam_score"],
    )
    create_box_plot(df, "exam_score", "department")
    create_line_chart(df, "semester", "exam_score")

    pd.testing.assert_frame_equal(df, original_df)

    print("Original dataset preservation test passed.")
    
    
@pytest.mark.parametrize(
    "bins",
    [0, -1, 1.5, "10", True, None],
)
def test_histogram_rejects_invalid_bins(bins) -> None:
    df = create_sample_dataset()

    with pytest.raises((TypeError, ValueError)):
        create_histogram(df, "exam_score", bins=bins)


def test_histogram_rejects_all_missing_values() -> None:
    df = pd.DataFrame({"score": [None, None, None]})

    with pytest.raises(ValueError):
        create_histogram(df, "score")


def test_visualization_rejects_non_dataframe() -> None:
    with pytest.raises(TypeError):
        create_histogram([1, 2, 3], "score")


def test_visualization_rejects_duplicate_columns() -> None:
    df = pd.DataFrame(
        [[1, 2], [3, 4]],
        columns=["score", "score"],
    )

    with pytest.raises(ValueError):
        create_histogram(df, "score")


def test_heatmap_handles_constant_columns() -> None:
    df = pd.DataFrame({
        "constant": [5, 5, 5, 5],
        "variable": [1, 2, 3, 4],
        "another": [4, 3, 2, 1],
    })

    result = create_correlation_heatmap(df)

    validate_chart_result(result, "heatmap")
    json.dumps(result, allow_nan=False)


def test_heatmap_rejects_all_constant_columns() -> None:
    df = pd.DataFrame({
        "first": [5, 5, 5],
        "second": [10, 10, 10],
    })

    with pytest.raises(ValueError):
        create_correlation_heatmap(df)


def test_chart_results_are_strictly_json_serializable() -> None:
    df = create_sample_dataset()

    results = [
        create_histogram(df, "exam_score"),
        create_bar_chart(df, "department"),
        create_scatter_plot(df, "study_hours", "exam_score"),
        create_correlation_heatmap(
            df,
            ["study_hours", "attendance", "exam_score"],
        ),
        create_box_plot(df, "exam_score"),
        create_line_chart(df, "semester", "exam_score"),
    ]

    for result in results:
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    print("=" * 60)
    print("AXIS VISUALIZATION TOOLS TEST")
    print("=" * 60)

    test_functions = [
        test_histogram,
        test_bar_chart,
        test_aggregated_bar_chart,
        test_scatter_plot,
        test_correlation_heatmap,
        test_box_plot,
        test_line_chart,
        test_invalid_column,
        test_invalid_chart_parameters,
        test_empty_dataset,
        test_non_numeric_column_validation,
        test_original_dataset_preservation,
    ]

    for test_function in test_functions:
        test_function()

    print("=" * 60)
    print("ALL VISUALIZATION TOOL TESTS COMPLETED")
    print("=" * 60)
