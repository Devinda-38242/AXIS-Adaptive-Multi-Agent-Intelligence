
import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

def _validate_dataset(df: pd.DataFrame) -> None:
    """Validate the dataset before visualization."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot visualize an empty dataset.")

    if len(df.columns) == 0:
        raise ValueError("Dataset contains no columns.")

    if not df.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names.")


def _validate_columns(
    df: pd.DataFrame,
    columns: list[str],
) -> None:
    """Check whether requested columns exist."""

    if not columns:
        raise ValueError("At least one column must be selected.")

    missing_columns = [
        column for column in columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Columns not found in dataset: {missing_columns}"
        )


def _serialize_figure(
    fig: go.Figure,
    chart_type: str,
    title: str,
) -> dict[str, Any]:
    """Convert a Plotly figure into frontend-compatible JSON."""

    figure_json = json.loads(fig.to_json())

    return {
        "chart_type": chart_type,
        "title": title,
        "figure": figure_json,
    }


def create_histogram(
    df: pd.DataFrame,
    column: str,
    bins: int = 20,
) -> dict[str, Any]:
    """Generate a histogram for a numerical column."""

    _validate_dataset(df)
    _validate_columns(df, [column])

    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer.")

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError("Histogram requires a numerical column.")

    data = df[column].dropna()

    if data.empty:
        raise ValueError("Selected column contains no valid values.")

    fig = px.histogram(
        df,
        x=column,
        nbins=bins,
        title=f"Distribution of {column}",
        labels={column: column},
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title=column,
        yaxis_title="Frequency",
        bargap=0.08,
    )

    return _serialize_figure(
        fig,
        "histogram",
        f"Distribution of {column}",
    )


def create_bar_chart(
    df: pd.DataFrame,
    x_column: str,
    y_column: str | None = None,
    aggregation: str = "count",
) -> dict[str, Any]:
    """Generate a categorical bar chart."""

    _validate_dataset(df)
    _validate_columns(
        df,
        [x_column] + ([y_column] if y_column else []),
    )

    if aggregation not in {"count", "sum", "mean", "median"}:
        raise ValueError("Unsupported aggregation method.")

    if y_column is None:
        counts = (
            df[x_column]
            .dropna()
            .value_counts()
            .reset_index()
        )

        counts.columns = [x_column, "count"]

        fig = px.bar(
            counts,
            x=x_column,
            y="count",
            title=f"Count by {x_column}",
        )

        title = f"Count by {x_column}"

    else:
        if not pd.api.types.is_numeric_dtype(df[y_column]):
            raise ValueError(
                "Bar chart aggregation requires a numerical Y column."
            )

        grouped = (
            df.groupby(x_column, dropna=False)[y_column]
            .agg(aggregation)
            .reset_index()
        )

        fig = px.bar(
            grouped,
            x=x_column,
            y=y_column,
            title=f"{aggregation.title()} {y_column} by {x_column}",
        )

        title = f"{aggregation.title()} {y_column} by {x_column}"

    fig.update_layout(
        template="plotly_white",
        xaxis_title=x_column,
        yaxis_title="Count" if y_column is None else y_column,
    )

    return _serialize_figure(fig, "bar", title)


def create_scatter_plot(
    df: pd.DataFrame,
    x_column: str,
    y_column: str,
    color_column: str | None = None,
) -> dict[str, Any]:
    """Generate a scatter plot for two numerical columns."""

    _validate_dataset(df)

    columns = [x_column, y_column]

    if color_column:
        columns.append(color_column)

    _validate_columns(df, columns)

    for column in [x_column, y_column]:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(
                f"Scatter plot requires numerical column: {column}"
            )

    selected_columns = columns

    clean_data = df[selected_columns].dropna(
        subset=[x_column, y_column]
    )

    if clean_data.empty:
        raise ValueError("No valid data available for scatter plot.")

    fig = px.scatter(
        clean_data,
        x=x_column,
        y=y_column,
        color=color_column,
        title=f"{y_column} vs {x_column}",
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title=x_column,
        yaxis_title=y_column,
    )

    return _serialize_figure(
        fig,
        "scatter",
        f"{y_column} vs {x_column}",
    )


def create_correlation_heatmap(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "pearson",
) -> dict[str, Any]:
    """Generate a numerical correlation heatmap."""

    _validate_dataset(df)

    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError("Unsupported correlation method.")

    if columns is None:
        selected_data = df.select_dtypes(include="number")
    else:
        _validate_columns(df, columns)
        selected_data = df[columns]

        non_numeric = [
            column
            for column in selected_data.columns
            if not pd.api.types.is_numeric_dtype(
                selected_data[column]
            )
        ]

        if non_numeric:
            raise ValueError(
                f"Correlation requires numerical columns: {non_numeric}"
            )

    if selected_data.shape[1] < 2:
        raise ValueError(
            "At least two numerical columns are required."
        )

    correlation = selected_data.corr(method=method)

    if correlation.isna().all().all():
        raise ValueError(
            "Unable to calculate correlations from the selected data."
        )

    fig = go.Figure(
        data=go.Heatmap(
            z=correlation.values.tolist(),
            x=correlation.columns.tolist(),
            y=correlation.index.tolist(),
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            zmid=0,
            colorbar={"title": "Correlation"},
        )
    )

    fig.update_layout(
        title=f"{method.title()} Correlation Heatmap",
        template="plotly_white",
        xaxis_title="Variables",
        yaxis_title="Variables",
    )

    return _serialize_figure(
        fig,
        "heatmap",
        f"{method.title()} Correlation Heatmap",
    )


def create_box_plot(
    df: pd.DataFrame,
    column: str,
    group_column: str | None = None,
) -> dict[str, Any]:
    """Generate a box plot for numerical data."""

    _validate_dataset(df)

    columns = [column]

    if group_column:
        columns.append(group_column)

    _validate_columns(df, columns)

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError("Box plot requires a numerical column.")

    clean_data = df[columns].dropna(subset=[column])

    if clean_data.empty:
        raise ValueError("No valid data available for box plot.")

    fig = px.box(
        clean_data,
        x=group_column,
        y=column,
        title=f"Distribution of {column}",
        points="outliers",
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title=group_column or "",
        yaxis_title=column,
    )

    return _serialize_figure(
        fig,
        "box",
        f"Distribution of {column}",
    )


def create_line_chart(
    df: pd.DataFrame,
    x_column: str,
    y_column: str,
    color_column: str | None = None,
) -> dict[str, Any]:
    """Generate a line chart for ordered data."""

    _validate_dataset(df)

    columns = [x_column, y_column]

    if color_column:
        columns.append(color_column)

    _validate_columns(df, columns)

    if not pd.api.types.is_numeric_dtype(df[y_column]):
        raise ValueError("Line chart Y column must be numerical.")

    clean_data = df[columns].dropna(
        subset=[x_column, y_column]
    )

    if clean_data.empty:
        raise ValueError("No valid data available for line chart.")

    fig = px.line(
        clean_data,
        x=x_column,
        y=y_column,
        color=color_column,
        markers=True,
        title=f"{y_column} Trend",
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title=x_column,
        yaxis_title=y_column,
    )

    return _serialize_figure(
        fig,
        "line",
        f"{y_column} Trend",
    )
