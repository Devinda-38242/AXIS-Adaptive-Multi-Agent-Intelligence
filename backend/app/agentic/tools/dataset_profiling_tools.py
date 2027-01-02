
from typing import Any

import numpy as np
import pandas as pd


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Generate a comprehensive statistical and data-quality
    profile of a pandas DataFrame.

    The function does not modify the original dataset.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot profile an empty dataset.")

    if len(df.columns) == 0:
        raise ValueError("Dataset contains no columns.")

    row_count, column_count = df.shape

    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        column for column in df.columns
        if column not in numeric_columns
    ]

    missing_counts = df.isnull().sum()
    duplicate_count = int(df.duplicated().sum())

    column_profiles = {}
    quality_issues = []
    recommendations = []
    non_finite_counts: dict[str, int] = {}

    # Numerical profiling
    for column in numeric_columns:

        series = df[column].dropna()
        finite_mask = np.isfinite(series.astype(float))
        non_finite_count = int((~finite_mask).sum())
        non_finite_counts[str(column)] = non_finite_count
        series = series[finite_mask]

        if series.empty:
            numerical_stats = None
            outlier_count = 0

        else:
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1

            lower_bound = q1 - (1.5 * iqr)
            upper_bound = q3 + (1.5 * iqr)

            outlier_count = int(
                ((series < lower_bound) |
                 (series > upper_bound)).sum()
            )

            numerical_stats = {
                "mean": float(series.mean()),
                "median": float(series.median()),
                "standard_deviation": float(series.std()),
                "minimum": float(series.min()),
                "maximum": float(series.max()),
                "q1": q1,
                "q3": q3,
                "iqr": float(iqr),
                "outlier_count": outlier_count,
                "outlier_percentage": round(
                    (outlier_count / len(series)) * 100, 2
                ),
            }

        column_profiles[str(column)] = {
            "data_type": str(df[column].dtype),
            "column_type": "numerical",
            "missing_values": int(missing_counts[column]),
            "non_finite_values": non_finite_count,
            "missing_percentage": round(
                (missing_counts[column] / row_count) * 100, 2
            ),
            "unique_values": int(df[column].nunique()),
            "statistics": numerical_stats,
        }

        if outlier_count > 0:
            quality_issues.append(
                f"Column '{column}' contains {outlier_count} "
                "potential outliers based on the IQR method."
            )

        if non_finite_count > 0:
            quality_issues.append(
                f"Column '{column}' contains {non_finite_count} non-finite numeric values."
            )
            recommendations.append(
                f"Review non-finite numeric values in '{column}' before downstream analysis."
            )

    # Categorical and other non-numerical profiling
    for column in categorical_columns:

        series = df[column]
        non_missing = series.dropna()

        unique_count = int(series.nunique())
        cardinality_ratio = round(
            unique_count / max(len(non_missing), 1), 4
        )

        top_values = (
            non_missing.astype(str)
            .value_counts()
            .head(10)
            .to_dict()
        )

        column_profiles[str(column)] = {
            "data_type": str(series.dtype),
            "column_type": (
                "datetime"
                if pd.api.types.is_datetime64_any_dtype(series)
                else "categorical"
            ),
            "missing_values": int(missing_counts[column]),
            "non_finite_values": 0,
            "missing_percentage": round(
                (missing_counts[column] / row_count) * 100, 2
            ),
            "unique_values": unique_count,
            "cardinality_ratio": cardinality_ratio,
            "top_values": {
                str(key): int(value)
                for key, value in top_values.items()
            },
        }

    # Dataset-level quality checks
    for column, missing_count in missing_counts.items():

        if missing_count > 0:
            percentage = round(
                (missing_count / row_count) * 100, 2
            )

            quality_issues.append(
                f"Column '{column}' contains {missing_count} "
                f"missing values ({percentage}%)."
            )

            recommendations.append(
                f"Review missing-value handling for '{column}'."
            )

    if duplicate_count > 0:
        quality_issues.append(
            f"Dataset contains {duplicate_count} duplicate rows."
        )

        recommendations.append(
            "Review duplicate records before analysis."
        )

    constant_columns = [
        str(column)
        for column in df.columns
        if df[column].nunique(dropna=False) <= 1
    ]

    if constant_columns:
        quality_issues.append(
            f"Constant or single-value columns detected: "
            f"{constant_columns}."
        )

        recommendations.append(
            "Review constant columns because they provide "
            "little analytical information."
        )

    if not quality_issues:
        recommendations.append(
            "No major data-quality issues were detected "
            "by the implemented checks."
        )

    return {
        "dataset_overview": {
            "row_count": row_count,
            "column_count": column_count,
            "memory_usage_bytes": int(
                df.memory_usage(deep=True).sum()
            ),
            "duplicate_rows": duplicate_count,
            "total_missing_values": int(
                missing_counts.sum()
            ),
            "non_finite_values": int(sum(non_finite_counts.values())),
        },
        "column_classification": {
            "numerical_columns": [
                str(column) for column in numeric_columns
            ],
            "categorical_columns": [
                str(column) for column in categorical_columns
                if not pd.api.types.is_datetime64_any_dtype(
                    df[column]
                )
            ],
            "datetime_columns": [
                str(column) for column in categorical_columns
                if pd.api.types.is_datetime64_any_dtype(
                    df[column]
                )
            ],
        },
        "column_profiles": column_profiles,
        "constant_columns": constant_columns,
        "data_quality": {
            "issues": quality_issues,
            "recommendations": recommendations,
            "quality_issue_count": len(quality_issues),
        },
        "profiling_successful": True,
    }
