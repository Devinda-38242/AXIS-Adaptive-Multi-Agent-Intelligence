
from pathlib import Path

import pandas as pd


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

    path = Path(file_path).expanduser()

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Provided path is not a file: {path}"
        )

    extension = path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported file format: {extension}. "
            f"Supported formats: {sorted(SUPPORTED_FORMATS)}"
        )

    try:
        if extension == ".csv":
            df = pd.read_csv(
                path,
                encoding=encoding,
            )

            selected_sheet = None

        else:
            excel_file = pd.ExcelFile(
                path,
                engine="openpyxl",
            )

            available_sheets = excel_file.sheet_names

            if not available_sheets:
                raise ValueError("Excel workbook contains no worksheets.")

            if isinstance(sheet_name, int):
                if sheet_name < 0 or sheet_name >= len(available_sheets):
                    raise ValueError(
                        f"Invalid sheet index: {sheet_name}. "
                        f"Available sheets: {available_sheets}"
                    )

                selected_sheet = available_sheets[sheet_name]

            elif isinstance(sheet_name, str):
                if sheet_name not in available_sheets:
                    raise ValueError(
                        f"Sheet '{sheet_name}' not found. "
                        f"Available sheets: {available_sheets}"
                    )

                selected_sheet = sheet_name

            else:
                raise TypeError(
                    "sheet_name must be a string or integer."
                )

            df = pd.read_excel(
                excel_file,
                sheet_name=selected_sheet,
            )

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
            "file_path": str(path.resolve()),
            "file_format": extension.lstrip("."),
            "file_size_bytes": path.stat().st_size,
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

    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        ImportError,
        OSError,
    ) as error:
        raise ValueError(
            f"Unable to load dataset '{path.name}': {error}"
        ) from error
