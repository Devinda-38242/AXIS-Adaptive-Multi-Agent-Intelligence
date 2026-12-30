
from io import TextIOWrapper

import pandas as pd

from app.agentic.tools.ingestion_validation import (
    open_validated_file,
    validate_input_path,
)
from app.core.config import settings

SUPPORTED_FORMATS = {".csv", ".xlsx"}


def load_dataset(
    file_path: str,
    sheet_name: str | int | None = 0,
    encoding: str = "utf-8",
) -> tuple[pd.DataFrame, dict]:
    """
    Load a dataset from a supported CSV or Excel file.

    Parameters:
        file_path: Path to the source dataset.
        sheet_name: Excel sheet name or index. Defaults to the first sheet.
        encoding: Character encoding used for CSV files.

    Returns:
        A tuple containing:
            - Loaded pandas DataFrame
            - Ingestion metadata
    """

    path = validate_input_path(file_path, label="Dataset")
    extension = path.suffix.lower()
    if extension not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported file format: {extension}. "
            f"Supported formats: {sorted(SUPPORTED_FORMATS)}"
        )

    available_sheets = None
    with open_validated_file(
        path,
        label="Dataset",
        maximum_size_bytes=settings.DATASET_MAX_FILE_SIZE_BYTES,
    ) as (path, source, file_size_bytes):
        if extension == ".csv":
            try:
                text_source = TextIOWrapper(source, encoding=encoding)
                df = pd.read_csv(text_source)
            except Exception as error:
                raise ValueError(
                    "Unable to load dataset: malformed or unreadable file."
                ) from error
            selected_sheet = None
        else:
            try:
                excel_file = pd.ExcelFile(source, engine="openpyxl")
            except Exception as error:
                raise ValueError(
                    "Unable to load dataset: malformed or unreadable file."
                ) from error

            with excel_file:
                available_sheets = excel_file.sheet_names
                if not available_sheets:
                    raise ValueError("Excel workbook contains no worksheets.")

                if isinstance(sheet_name, int):
                    if sheet_name < 0 or sheet_name >= len(available_sheets):
                        raise ValueError("Invalid sheet index.")
                    selected_sheet = available_sheets[sheet_name]
                elif isinstance(sheet_name, str):
                    if sheet_name not in available_sheets:
                        raise ValueError("Selected worksheet was not found.")
                    selected_sheet = sheet_name
                else:
                    raise TypeError("sheet_name must be a string or integer.")

                try:
                    df = pd.read_excel(
                        excel_file,
                        sheet_name=selected_sheet,
                    )
                except Exception as error:
                    raise ValueError(
                        "Unable to load dataset: malformed or unreadable file."
                    ) from error

        if df.empty:
            raise ValueError(
                "The selected dataset contains no data rows."
            )

        if len(df.columns) == 0:
            raise ValueError(
                "The selected dataset contains no columns."
            )

        metadata = {
            "file_name": path.name,
            "file_path": path.name,
            "file_format": extension.lstrip("."),
            "file_size_bytes": file_size_bytes,
            "rows": len(df),
            "column_count": len(df.columns),
            "columns": [str(column) for column in df.columns],
            "selected_sheet": selected_sheet,
            "available_sheets": (
                available_sheets
                if extension == ".xlsx"
                else None
            ),
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "ingestion_successful": True,
        }

        return df, metadata
