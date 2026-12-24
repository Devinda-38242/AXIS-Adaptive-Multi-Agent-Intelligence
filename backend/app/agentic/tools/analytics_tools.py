
import math

import pandas as pd


def _validate_dataset(df: pd.DataFrame) -> None:
    """Validate the dataset before performing analysis."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if len(df.columns) == 0:
        raise ValueError("Dataset contains no columns.")


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    """Remove missing and non-finite values from numeric data."""

    cleaned = series.dropna()

    if pd.api.types.is_numeric_dtype(cleaned):
        cleaned = cleaned[
            cleaned.map(
                lambda value: math.isfinite(float(value))
                if pd.notna(value) else False
            )
        ]

    return cleaned


def _safe_float(value):
    """Convert a numeric value into a JSON-safe float."""

    if pd.isna(value):
        return None

    result = float(value)

    return result if math.isfinite(result) else None


def descriptive_statistics(df: pd.DataFrame) -> dict:
    """
    Calculate descriptive statistics for numerical columns
    and summary information for categorical columns.
    """

    _validate_dataset(df)

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        exclude="number"
    ).columns.tolist()

    numeric_summary = {}

    for column in numeric_columns:
        series = _clean_numeric_series(df[column])

        if series.empty:
            continue

        modes = series.mode().tolist()

        numeric_summary[column] = {
            "count": int(series.count()),
            "mean": _safe_float(series.mean()),
            "median": _safe_float(series.median()),
            "mode": [
                _safe_float(value) for value in modes
            ],
            "standard_deviation": (
                _safe_float(series.std())
                if series.count() > 1 else None
            ),
            "variance": (
                _safe_float(series.var())
                if series.count() > 1 else None
            ),
            "minimum": _safe_float(series.min()),
            "maximum": _safe_float(series.max()),
            "quartiles": {
                "25%": _safe_float(series.quantile(0.25)),
                "50%": _safe_float(series.quantile(0.50)),
                "75%": _safe_float(series.quantile(0.75)),
            },
        }

    categorical_summary = {}

    for column in categorical_columns:
        series = df[column].dropna()

        modes = series.mode()

        categorical_summary[column] = {
            "unique_values": int(series.nunique()),
            "most_frequent": (
                str(modes.iloc[0])
                if not modes.empty else None
            ),
            "frequency": {
                str(key): int(value)
                for key, value in (
                    series.value_counts().head(10).items()
                )
            },
            "missing_values": int(df[column].isna().sum()),
        }

    return {
        "numeric_statistics": numeric_summary,
        "categorical_statistics": categorical_summary,
    }


def correlation_analysis(
    df: pd.DataFrame,
    method: str = "pearson",
) -> dict:
    """
    Calculate correlations between numerical columns.

    Missing and infinite values are excluded.
    """

    _validate_dataset(df)

    valid_methods = {"pearson", "spearman", "kendall"}

    if method not in valid_methods:
        raise ValueError(
            f"Invalid correlation method. Choose from {valid_methods}."
        )

    numeric_df = df.select_dtypes(include="number").copy()

    for column in numeric_df.columns:
        numeric_df[column] = _clean_numeric_series(
            numeric_df[column]
        )

    if numeric_df.shape[1] < 2:
        return {
            "method": method,
            "correlation_matrix": {},
            "message": "At least two numerical columns are required.",
        }

    correlation_matrix = numeric_df.corr(method=method)

    matrix = {}

    for column, values in correlation_matrix.to_dict().items():
        matrix[column] = {
            key: _safe_float(value)
            if pd.isna(value) else round(float(value), 4)
            for key, value in values.items()
        }

    return {
        "method": method,
        "correlation_matrix": matrix,
    }


def distribution_analysis(df: pd.DataFrame) -> dict:
    """
    Analyse numerical distributions and categorical frequencies.
    """

    _validate_dataset(df)

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        exclude="number"
    ).columns.tolist()

    numeric_distributions = {}

    for column in numeric_columns:
        series = _clean_numeric_series(df[column])

        if series.empty:
            continue

        frequency = {
            str(float(key)): int(value)
            for key, value in (
                series.value_counts().head(10).items()
            )
        }

        numeric_distributions[column] = {
            "skewness": (
                _safe_float(series.skew())
                if series.count() > 2 else None
            ),
            "quartiles": {
                "25%": _safe_float(series.quantile(0.25)),
                "50%": _safe_float(series.quantile(0.50)),
                "75%": _safe_float(series.quantile(0.75)),
            },
            "unique_values": int(series.nunique()),
            "frequency": frequency,
            "missing_values": int(df[column].isna().sum()),
            "non_finite_values": int(
                (df[column].notna() & ~df[column].map(
                    lambda value: math.isfinite(float(value))
                )).sum()
            ),
        }

    categorical_distributions = {}

    for column in categorical_columns:
        categorical_distributions[column] = {
            str(key): int(value)
            for key, value in (
                df[column].value_counts().head(10).items()
            )
        }

    return {
        "numeric_distributions": numeric_distributions,
        "categorical_distributions": categorical_distributions,
    }


def group_analysis(
    df: pd.DataFrame,
    group_by: str,
    metric: str | None = None,
) -> dict:
    """
    Compare numerical measurements across groups.

    If metric is provided, analyse that numerical column.
    Otherwise, analyse all available numerical columns.
    """

    _validate_dataset(df)

    if group_by not in df.columns:
        raise ValueError(
            f"Grouping column '{group_by}' does not exist."
        )

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if metric is not None:
        if metric not in df.columns:
            raise ValueError(
                f"Metric column '{metric}' does not exist."
            )

        if metric not in numeric_columns:
            raise ValueError(
                f"Metric '{metric}' must be numerical."
            )

        selected_columns = [metric]

    else:
        selected_columns = [
            column for column in numeric_columns
            if column != group_by
        ]

    if not selected_columns:
        return {
            "group_by": group_by,
            "results": {},
            "message": "No numerical columns available for group analysis.",
        }

    working_df = df[[group_by] + selected_columns].copy()

    for column in selected_columns:
        working_df[column] = _clean_numeric_series(
            working_df[column]
        )

    grouped = working_df.groupby(
        group_by,
        dropna=False,
        observed=True,
    )[selected_columns].agg(
        ["count", "mean", "median", "min", "max"]
    )

    results = {}

    for group, row in grouped.iterrows():
        group_name = (
            "<missing>" if pd.isna(group) else str(group)
        )

        results[group_name] = {}

        for column in selected_columns:
            results[group_name][column] = {}

            for statistic in ["count", "mean", "median", "min", "max"]:
                value = row[(column, statistic)]

                if pd.isna(value):
                    results[group_name][column][statistic] = None

                elif statistic == "count":
                    results[group_name][column][statistic] = int(value)

                else:
                    results[group_name][column][statistic] = float(value)

    return {
        "group_by": group_by,
        "analysed_columns": selected_columns,
        "results": results,
    }
