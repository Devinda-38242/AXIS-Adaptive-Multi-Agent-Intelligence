
import pandas as pd
import pytest

from app.agentic.tools.dataset_profiling_tools import profile_dataset


@pytest.fixture
def sample_dataset():
    return pd.DataFrame({
        "student_id": [1, 2, 3, 4, 5],
        "study_hours": [2.0, 3.5, 4.0, 5.5, 100.0],
        "attendance": [80, 85, 90, None, 95],
        "department": [
            "IT",
            "Business",
            "IT",
            "Engineering",
            "IT",
        ],
        "constant_column": ["A", "A", "A", "A", "A"],
    })


def test_profile_dataset_success(sample_dataset):
    result = profile_dataset(sample_dataset)

    assert result["profiling_successful"] is True
    assert result["dataset_overview"]["row_count"] == 5
    assert result["dataset_overview"]["column_count"] == 5


def test_column_classification(sample_dataset):
    result = profile_dataset(sample_dataset)

    assert "study_hours" in result["column_classification"]["numerical_columns"]
    assert "attendance" in result["column_classification"]["numerical_columns"]
    assert "department" in result["column_classification"]["categorical_columns"]


def test_missing_value_detection(sample_dataset):
    result = profile_dataset(sample_dataset)

    assert result["dataset_overview"]["total_missing_values"] == 1
    assert result["column_profiles"]["attendance"]["missing_values"] == 1


def test_numerical_statistics(sample_dataset):
    result = profile_dataset(sample_dataset)

    stats = result["column_profiles"]["study_hours"]["statistics"]

    assert stats["mean"] == pytest.approx(23.0)
    assert stats["median"] == pytest.approx(4.0)
    assert stats["minimum"] == pytest.approx(2.0)
    assert stats["maximum"] == pytest.approx(100.0)


def test_outlier_detection(sample_dataset):
    result = profile_dataset(sample_dataset)

    stats = result["column_profiles"]["study_hours"]["statistics"]

    assert stats["outlier_count"] == 1


def test_unique_value_count(sample_dataset):
    result = profile_dataset(sample_dataset)

    assert result["column_profiles"]["department"]["unique_values"] == 3


def test_constant_column_detection(sample_dataset):
    result = profile_dataset(sample_dataset)

    assert "constant_column" in result["constant_columns"]


def test_data_quality_recommendations(sample_dataset):
    result = profile_dataset(sample_dataset)

    assert result["data_quality"]["quality_issue_count"] > 0
    assert len(result["data_quality"]["recommendations"]) > 0


def test_original_dataset_is_not_modified(sample_dataset):
    original = sample_dataset.copy(deep=True)

    profile_dataset(sample_dataset)

    pd.testing.assert_frame_equal(sample_dataset, original)


def test_empty_dataset_rejected():
    with pytest.raises(ValueError):
        profile_dataset(pd.DataFrame())


def test_invalid_input_rejected():
    with pytest.raises(TypeError):
        profile_dataset("invalid dataset")



def test_all_missing_numerical_column():
    df = pd.DataFrame({
        "score": pd.Series(
            [float("nan"), float("nan"), float("nan")],
            dtype="float64",
        ),
        "department": ["IT", "Business", "Engineering"],
    })

    result = profile_dataset(df)

    assert result["column_profiles"]["score"]["statistics"] is None
    assert result["column_profiles"]["score"]["missing_values"] == 3



def test_datetime_column_classification():
    df = pd.DataFrame({
        "created_at": pd.to_datetime([
            "2026-01-01",
            "2026-01-02",
            "2026-01-03",
        ])
    })

    result = profile_dataset(df)

    assert "created_at" in result["column_classification"]["datetime_columns"]


def test_duplicate_row_detection():
    df = pd.DataFrame({
        "student_id": [1, 2, 2],
        "score": [70, 80, 80],
    })

    result = profile_dataset(df)

    assert result["dataset_overview"]["duplicate_rows"] == 1


def test_non_finite_numeric_values_are_reported_without_poisoning_statistics():
    df = pd.DataFrame({"value": [1.0, float("inf"), 3.0]})

    result = profile_dataset(df)

    assert result["dataset_overview"]["non_finite_values"] == 1
    assert result["column_profiles"]["value"]["non_finite_values"] == 1
    assert result["column_profiles"]["value"]["statistics"]["mean"] == pytest.approx(2.0)
    assert any("non-finite" in issue for issue in result["data_quality"]["issues"])
