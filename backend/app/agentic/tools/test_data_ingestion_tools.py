
import pandas as pd
import pytest

from app.agentic.tools.data_ingestion_tools import load_dataset


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "student_id": [1, 2, 3, 4],
        "study_hours": [2.5, 4.0, 6.5, 3.0],
        "department": [
            "IT",
            "Business",
            "Engineering",
            "IT",
        ],
        "exam_score": [65, 72, 91, 68],
    })


def test_load_csv_success(tmp_path, sample_dataframe):
    file_path = tmp_path / "students.csv"
    sample_dataframe.to_csv(file_path, index=False)

    df, metadata = load_dataset(str(file_path))

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 4
    assert list(df.columns) == list(sample_dataframe.columns)
    assert metadata["file_format"] == "csv"
    assert metadata["rows"] == 4
    assert metadata["ingestion_successful"] is True


def test_load_excel_success(tmp_path, sample_dataframe):
    file_path = tmp_path / "students.xlsx"
    sample_dataframe.to_excel(file_path, index=False)

    df, metadata = load_dataset(str(file_path))

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 4
    assert metadata["file_format"] == "xlsx"
    assert metadata["rows"] == 4
    assert metadata["ingestion_successful"] is True


def test_load_excel_selected_sheet(tmp_path, sample_dataframe):
    file_path = tmp_path / "students.xlsx"

    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        sample_dataframe.to_excel(
            writer,
            sheet_name="Students",
            index=False,
        )

        sample_dataframe.head(2).to_excel(
            writer,
            sheet_name="Top Students",
            index=False,
        )

    df, metadata = load_dataset(
        str(file_path),
        sheet_name="Top Students",
    )

    assert len(df) == 2
    assert metadata["selected_sheet"] == "Top Students"
    assert "Students" in metadata["available_sheets"]


def test_load_excel_by_sheet_index(tmp_path, sample_dataframe):
    file_path = tmp_path / "students.xlsx"

    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        sample_dataframe.to_excel(
            writer,
            sheet_name="Students",
            index=False,
        )

        sample_dataframe.head(2).to_excel(
            writer,
            sheet_name="Top Students",
            index=False,
        )

    df, metadata = load_dataset(
        str(file_path),
        sheet_name=1,
    )

    assert len(df) == 2
    assert metadata["selected_sheet"] == "Top Students"


def test_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_dataset("nonexistent_dataset.csv")


def test_unsupported_file_format(tmp_path):
    file_path = tmp_path / "students.txt"
    file_path.write_text("sample data")

    with pytest.raises(ValueError, match="Unsupported file format"):
        load_dataset(str(file_path))


def test_invalid_excel_sheet(tmp_path, sample_dataframe):
    file_path = tmp_path / "students.xlsx"
    sample_dataframe.to_excel(file_path, index=False)

    with pytest.raises(ValueError, match="Invalid sheet index"):
        load_dataset(str(file_path), sheet_name=5)


def test_empty_csv(tmp_path):
    file_path = tmp_path / "empty.csv"
    file_path.write_text("")

    with pytest.raises(ValueError, match="Unable to load dataset"):
        load_dataset(str(file_path))


def test_empty_dataset_rejected(tmp_path):
    file_path = tmp_path / "empty.csv"
    file_path.write_text("student_id,exam_score\n")

    with pytest.raises(ValueError, match="no data rows"):
        load_dataset(str(file_path))
