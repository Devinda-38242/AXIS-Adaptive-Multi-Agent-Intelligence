
import pandas as pd
import pytest

from app.agentic.tools.analytics_tools import (
    descriptive_statistics,
    correlation_analysis,
    distribution_analysis,
    group_analysis,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "department": ["IT", "IT", "Business", "Business", "IT", "Business"],
        "study_hours": [3.0, 5.0, 4.0, 7.0, 6.0, 8.0],
        "attendance": [70, 80, 75, 90, 85, 95],
        "exam_score": [60, 70, 65, 85, 78, 92],
    })


# --------------------------------------------------
# DESCRIPTIVE STATISTICS
# --------------------------------------------------

def test_descriptive_statistics_numeric(sample_df):
    result = descriptive_statistics(sample_df)

    stats = result["numeric_statistics"]["study_hours"]

    assert stats["count"] == 6
    assert stats["mean"] == pytest.approx(5.5)
    assert stats["median"] == pytest.approx(5.5)
    assert stats["minimum"] == 3.0
    assert stats["maximum"] == 8.0


def test_descriptive_statistics_categorical(sample_df):
    result = descriptive_statistics(sample_df)

    stats = result["categorical_statistics"]["department"]

    assert stats["unique_values"] == 2
    assert stats["most_frequent"] == "Business"
    assert stats["frequency"]["IT"] == 3
    assert stats["frequency"]["Business"] == 3


def test_descriptive_statistics_handles_missing_values():
    df = pd.DataFrame({
        "score": [10.0, 20.0, None, 30.0],
        "department": ["IT", None, "Business", "IT"],
    })

    result = descriptive_statistics(df)

    assert result["numeric_statistics"]["score"]["count"] == 3
    assert result["numeric_statistics"]["score"]["mean"] == 20.0
    assert result["categorical_statistics"]["department"]["unique_values"] == 2


def test_descriptive_statistics_all_missing_numeric_column():
    df = pd.DataFrame({
        "score": pd.Series([None, None], dtype="float64"),
    })

    result = descriptive_statistics(df)

    assert result["numeric_statistics"] == {}


# --------------------------------------------------
# CORRELATION ANALYSIS
# --------------------------------------------------

@pytest.mark.parametrize(
    "method",
    ["pearson", "spearman", "kendall"],
)
def test_correlation_analysis_supported_methods(sample_df, method):
    result = correlation_analysis(sample_df, method=method)

    assert result["method"] == method
    assert "study_hours" in result["correlation_matrix"]
    assert "exam_score" in result["correlation_matrix"]


def test_correlation_analysis_invalid_method(sample_df):
    with pytest.raises(ValueError, match="Invalid correlation method"):
        correlation_analysis(sample_df, method="invalid")


def test_correlation_analysis_requires_two_numeric_columns():
    df = pd.DataFrame({
        "department": ["IT", "Business"],
        "score": [70, 80],
    })

    result = correlation_analysis(df)

    assert result["correlation_matrix"] == {}
    assert "At least two numerical columns" in result["message"]


def test_correlation_analysis_constant_column():
    df = pd.DataFrame({
        "constant": [5, 5, 5, 5],
        "score": [10, 20, 30, 40],
    })

    result = correlation_analysis(df)

    assert result["correlation_matrix"]["constant"]["score"] is None


# --------------------------------------------------
# DISTRIBUTION ANALYSIS
# --------------------------------------------------

def test_distribution_analysis_numeric(sample_df):
    result = distribution_analysis(sample_df)

    distribution = result["numeric_distributions"]["study_hours"]

    assert distribution["unique_values"] == 6
    assert distribution["quartiles"]["25%"] == pytest.approx(4.25)
    assert distribution["quartiles"]["50%"] == pytest.approx(5.5)
    assert distribution["quartiles"]["75%"] == pytest.approx(6.75)


def test_distribution_analysis_skewness():
    df = pd.DataFrame({
        "score": [10, 20, 30, 40],
    })

    result = distribution_analysis(df)

    assert result["numeric_distributions"]["score"]["skewness"] is not None


def test_distribution_analysis_categorical(sample_df):
    result = distribution_analysis(sample_df)

    frequencies = result["categorical_distributions"]["department"]

    assert frequencies["IT"] == 3
    assert frequencies["Business"] == 3


def test_distribution_analysis_handles_missing_values():
    df = pd.DataFrame({
        "score": [10, 20, None, 40],
        "department": ["IT", "IT", None, "Business"],
    })

    result = distribution_analysis(df)

    assert result["numeric_distributions"]["score"]["unique_values"] == 3
    assert result["categorical_distributions"]["department"]["IT"] == 2


# --------------------------------------------------
# GROUP ANALYSIS
# --------------------------------------------------

def test_group_analysis_single_metric(sample_df):
    result = group_analysis(
        sample_df,
        group_by="department",
        metric="exam_score",
    )

    assert result["group_by"] == "department"
    assert result["analysed_columns"] == ["exam_score"]

    assert result["results"]["IT"]["exam_score"]["count"] == 3
    assert result["results"]["IT"]["exam_score"]["mean"] == pytest.approx(
        (60 + 70 + 78) / 3
    )


def test_group_analysis_all_numeric_columns(sample_df):
    result = group_analysis(
        sample_df,
        group_by="department",
    )

    assert "study_hours" in result["analysed_columns"]
    assert "attendance" in result["analysed_columns"]
    assert "exam_score" in result["analysed_columns"]


def test_group_analysis_invalid_group_column(sample_df):
    with pytest.raises(ValueError, match="does not exist"):
        group_analysis(sample_df, group_by="unknown")


def test_group_analysis_invalid_metric(sample_df):
    with pytest.raises(ValueError, match="must be numerical"):
        group_analysis(
            sample_df,
            group_by="department",
            metric="department",
        )


def test_group_analysis_missing_group_values():
    df = pd.DataFrame({
        "department": ["IT", None, "IT"],
        "score": [70, 80, 90],
    })

    result = group_analysis(
        df,
        group_by="department",
        metric="score",
    )

    assert "IT" in result["results"]
    assert "<missing>" in result["results"]
    assert result["results"]["<missing>"]["score"]["mean"] == 80.0


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

def test_analysis_rejects_non_dataframe():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        descriptive_statistics([1, 2, 3])


def test_analysis_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="Dataset is empty"):
        descriptive_statistics(pd.DataFrame())


def test_all_analysis_functions_reject_empty_dataframe():
    df = pd.DataFrame()

    functions = [
        descriptive_statistics,
        correlation_analysis,
        distribution_analysis,
    ]

    for function in functions:
        with pytest.raises(ValueError, match="Dataset is empty"):
            function(df)

    with pytest.raises(ValueError, match="Dataset is empty"):
        group_analysis(df, group_by="department")


# --------------------------------------------------
# DATA INTEGRITY
# --------------------------------------------------

def test_analytics_tools_do_not_modify_original_dataframe(sample_df):
    original_df = sample_df.copy(deep=True)

    descriptive_statistics(sample_df)
    correlation_analysis(sample_df)
    distribution_analysis(sample_df)
    group_analysis(sample_df, group_by="department")

    pd.testing.assert_frame_equal(sample_df, original_df)


# --------------------------------------------------
# EXTENDED STATISTICAL ANALYSIS
# --------------------------------------------------

def test_descriptive_statistics_includes_variance():
    df = pd.DataFrame({
        "score": [10, 20, 30, 40],
    })

    result = descriptive_statistics(df)
    stats = result["numeric_statistics"]["score"]

    assert stats["variance"] == pytest.approx(166.6666667)


def test_descriptive_statistics_includes_numerical_mode():
    df = pd.DataFrame({
        "score": [10, 20, 20, 30, 30, 40],
    })

    result = descriptive_statistics(df)
    stats = result["numeric_statistics"]["score"]

    assert stats["mode"] == [20.0, 30.0]


def test_descriptive_statistics_handles_single_value():
    df = pd.DataFrame({
        "score": [10],
    })

    result = descriptive_statistics(df)
    stats = result["numeric_statistics"]["score"]

    assert stats["count"] == 1
    assert stats["variance"] is None
    assert stats["standard_deviation"] is None


def test_distribution_analysis_includes_numerical_frequency():
    df = pd.DataFrame({
        "score": [10, 20, 20, 30, 30, 30],
    })

    result = distribution_analysis(df)
    frequency = result["numeric_distributions"]["score"]["frequency"]

    assert frequency["30.0"] == 3
    assert frequency["20.0"] == 2
    assert frequency["10.0"] == 1


def test_analysis_handles_infinite_values():
    df = pd.DataFrame({
        "score": [10.0, 20.0, float("inf"), float("-inf")],
    })

    result = descriptive_statistics(df)
    stats = result["numeric_statistics"]["score"]

    assert stats["count"] == 2
    assert stats["mean"] == 15.0
    assert stats["minimum"] == 10.0
    assert stats["maximum"] == 20.0


def test_correlation_analysis_handles_infinite_values():
    df = pd.DataFrame({
        "first": [1.0, 2.0, 3.0, float("inf")],
        "second": [2.0, 4.0, 6.0, 8.0],
    })

    result = correlation_analysis(df)

    assert result["correlation_matrix"]["first"]["second"] == pytest.approx(1.0)
