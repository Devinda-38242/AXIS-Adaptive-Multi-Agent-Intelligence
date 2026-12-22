
import pandas as pd

def inspect_dataset(df: pd.DataFrame) -> dict:
    """
    Inspect a dataset and return its structural information.
    """
    
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    
    if df.empty:
        raise ValueError("Dataset is empty.")
    
    return {
        "rows": len(df),
        "column_count": len(df.columns),
        "columns": list(df.columns),
        "data_types": {
            column: str(dtype)
            for column, dtype in df.dtypes.items()
        },
        "missing_values": {
            column: int(count)
            for column, count in df.isnull().sum().items()
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_bytes": int(
            df.memory_usage(deep=True).sum()
        ),
    }
    

def clean_dataset(
    df: pd.DataFrame,
    remove_duplicates: bool = True,
    missing_strategy: str = "none",
) -> tuple[pd.DataFrame, dict]:
    """
    Clean a dataset using explicitly selected operations.

    Missing value strategies:
        none: Keep missing values unchanged.
        drop_rows: Remove rows containing missing values.
        fill: Fill numeric columns with their median
              and categorical columns with their mode.
    """
    
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    
    if df.empty:
        raise ValueError("Dataset is empty.")
    
    valid_strategies = {"none", "drop_rows", "fill"}
    
    if missing_strategy not in valid_strategies:
        raise ValueError(
            f"Invalid missing strategy. Choose from: "
            f"{valid_strategies}"
        )

    # Preserve the original dataset.
    cleaned_df = df.copy(deep=True)

    original_rows = len(cleaned_df)
    original_duplicates = int(cleaned_df.duplicated().sum())

    operations = []

    # Remove duplicate records.
    if remove_duplicates:
        cleaned_df = cleaned_df.drop_duplicates()

        if original_duplicates:
            operations.append(
                f"Removed {original_duplicates} duplicate rows."
            )

    # Handle missing values.
    if missing_strategy == "drop_rows":
        missing_rows = int(cleaned_df.isnull().any(axis=1).sum())

        cleaned_df = cleaned_df.dropna()

        operations.append(
            f"Removed {missing_rows} rows containing missing values."
        )

    elif missing_strategy == "fill":

        for column in cleaned_df.columns:

            if not cleaned_df[column].isnull().any():
                continue

            if pd.api.types.is_numeric_dtype(cleaned_df[column]):
                fill_value = cleaned_df[column].median()

            else:
                modes = cleaned_df[column].mode(dropna=True)

                if modes.empty:
                    continue

                fill_value = modes.iloc[0]

            if pd.notna(fill_value):
                cleaned_df[column] = (
                    cleaned_df[column].fillna(fill_value)
                )

                operations.append(
                    f"Filled missing values in '{column}'."
                )

    remaining_missing = int(cleaned_df.isnull().sum().sum())

    processing_report = {
        "original_rows": original_rows,
        "processed_rows": len(cleaned_df),
        "rows_removed": original_rows - len(cleaned_df),
        "duplicates_found": original_duplicates,
        "missing_strategy": missing_strategy,
        "remaining_missing_values": remaining_missing,
        "operations_performed": operations,
        "processing_successful": True,
    }

    return cleaned_df, processing_report
