
import pandas as pd


def _validate_dataset(df: pd.DataFrame) -> None:
    """Validate the dataset before performing analysis."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if len(df.columns) == 0:
        raise ValueError("Dataset contains no columns.")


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
        series = df[column].dropna()

        if series.empty:
            continue

        numeric_summary[column] = {
            "count": int(series.count()),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "standard_deviation": (
                float(series.std())
                if series.count() > 1 else None
            ),
            "minimum": float(series.min()),
            "maximum": float(series.max()),
        }

    categorical_summary = {}

    for column in categorical_columns:
        series = df[column].dropna()

        categorical_summary[column] = {
            "unique_values": int(series.nunique()),
            "most_frequent": (
                str(series.mode().iloc[0])
                if not series.mode().empty else None
            ),
            "frequency": {
                str(key): int(value)
                for key, value in series.value_counts().head(10).items()
            },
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
    """

    _validate_dataset(df)

    valid_methods = {"pearson", "spearman", "kendall"}

    if method not in valid_methods:
        raise ValueError(
            f"Invalid correlation method. Choose from {valid_methods}."
        )

    numeric_df = df.select_dtypes(include="number")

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
            key: (
                round(float(value), 4)
                if pd.notna(value) else None
            )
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
        series = df[column].dropna()

        if series.empty:
            continue

        numeric_distributions[column] = {
            "skewness": (
                float(series.skew())
                if series.count() > 2 else None
            ),
            "quartiles": {
                "25%": float(series.quantile(0.25)),
                "50%": float(series.quantile(0.50)),
                "75%": float(series.quantile(0.75)),
            },
            "unique_values": int(series.nunique()),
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

    grouped = df.groupby(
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
