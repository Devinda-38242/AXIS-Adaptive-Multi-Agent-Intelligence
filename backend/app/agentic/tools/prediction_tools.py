
from math import ceil, sqrt
from typing import Any

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _safe_float(value: Any) -> float | None:
    """Convert a numerical result into a JSON-safe float."""

    if value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    return result if np.isfinite(result) else None


def _validate_feature_types(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    """Validate supported feature data types."""

    unsupported_columns = []

    for column in feature_columns:
        dtype = df[column].dtype

        supported = (
            pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_object_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(dtype)
        )

        if not supported:
            unsupported_columns.append(column)

    if unsupported_columns:
        raise ValueError(
            "Unsupported feature data types in columns: "
            f"{unsupported_columns}"
        )

    all_missing_columns = [
        column
        for column in feature_columns
        if df[column].notna().sum() == 0
    ]

    if all_missing_columns:
        raise ValueError(
            "Feature columns contain no usable values: "
            f"{all_missing_columns}"
        )

    numeric_columns = [
        column
        for column in feature_columns
        if pd.api.types.is_numeric_dtype(df[column])
        and not pd.api.types.is_bool_dtype(df[column])
    ]

    for column in numeric_columns:
        values = pd.to_numeric(
            df[column],
            errors="coerce",
        ).dropna()

        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(
                f"Feature column '{column}' contains infinite values."
            )


def validate_prediction_data(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    task_type: str,
) -> dict:
    """Validate a dataset before training a prediction model."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if not isinstance(target_column, str) or not target_column.strip():
        raise ValueError("A valid target column must be specified.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist."
        )

    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError(
            "At least one feature column must be specified."
        )

    if any(
        not isinstance(column, str) or not column.strip()
        for column in feature_columns
    ):
        raise ValueError("Feature column names must be non-empty strings.")

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Duplicate feature columns are not allowed.")

    if target_column in feature_columns:
        raise ValueError(
            "The target column cannot also be a feature."
        )

    missing_columns = [
        column for column in feature_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Feature columns not found: {missing_columns}"
        )

    if task_type not in {"regression", "classification"}:
        raise ValueError(
            "task_type must be 'regression' or 'classification'."
        )

    _validate_feature_types(df, feature_columns)

    usable_rows = df[target_column].notna()

    if not usable_rows.any():
        raise ValueError(
            "The target column contains no usable values."
        )

    target = df.loc[usable_rows, target_column]

    if task_type == "regression":
        if not pd.api.types.is_numeric_dtype(target):
            raise ValueError(
                "Regression requires a numerical target column."
            )

        try:
            target_values = target.to_numpy(dtype=float)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                "Regression target must contain valid numerical values."
            ) from error

        if not np.isfinite(target_values).all():
            raise ValueError(
                "Regression target contains infinite values."
            )

    else:
        if target.nunique() < 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        if target.isna().any():
            raise ValueError(
                "Classification target contains missing values."
            )

    return {
        "target_column": target_column,
        "feature_columns": feature_columns.copy(),
        "task_type": task_type,
        "total_rows": len(df),
        "usable_rows": int(usable_rows.sum()),
        "removed_target_rows": int((~usable_rows).sum()),
        "feature_count": len(feature_columns),
    }


def _build_preprocessing_pipeline(
    X: pd.DataFrame,
) -> ColumnTransformer:
    """Build preprocessing fitted only on training data."""

    numeric_columns = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore"),
                ),
            ]
        )

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise ValueError("No supported feature columns were found.")

    return ColumnTransformer(transformers=transformers)


def evaluate_regression_model(
    y_true,
    y_pred,
) -> dict:
    """Calculate standard regression evaluation metrics."""

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Actual and predicted values must have equal lengths."
        )

    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if not (
        np.isfinite(y_true).all()
        and np.isfinite(y_pred).all()
    ):
        raise ValueError(
            "Regression evaluation values must be finite."
        )

    mse = mean_squared_error(y_true, y_pred)

    return {
        "mae": _safe_float(mean_absolute_error(y_true, y_pred)),
        "mse": _safe_float(mse),
        "rmse": _safe_float(sqrt(mse)),
        "r2": (
            None
            if np.ptp(y_true) == 0
            else _safe_float(
                r2_score(y_true, y_pred, force_finite=False)
            )
        ),
    }


def evaluate_classification_model(
    y_true,
    y_pred,
) -> dict:
    """Calculate standard classification evaluation metrics."""

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Actual and predicted values must have equal lengths."
        )

    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    actual = pd.Series(y_true)
    predicted = pd.Series(y_pred)

    if actual.isna().any() or predicted.isna().any():
        raise ValueError(
            "Classification evaluation values cannot contain missing data."
        )

    labels = sorted(
        set(actual.tolist()) | set(predicted.tolist()),
        key=str,
    )

    report = classification_report(
        actual,
        predicted,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    # Convert all report metrics to finite JSON-safe values.
    safe_report = {}

    for label, values in report.items():
        if isinstance(values, dict):
            safe_report[label] = {
                key: (
                    _safe_float(value)
                    if key != "support"
                    else int(value)
                )
                for key, value in values.items()
            }
        else:
            safe_report[label] = _safe_float(values)

    return {
        "accuracy": _safe_float(
            accuracy_score(actual, predicted)
        ),
        "precision_macro": _safe_float(
            precision_score(
                actual,
                predicted,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": _safe_float(
            recall_score(
                actual,
                predicted,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": _safe_float(
            f1_score(
                actual,
                predicted,
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            actual,
            predicted,
            labels=labels,
        ).tolist(),
        "class_labels": [str(label) for label in labels],
        "classification_report": safe_report,
    }


def _prepare_training_data(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    task_type: str,
    test_size: float,
) -> tuple:
    """Validate and split data into training and testing sets."""

    if (
        isinstance(test_size, bool)
        or not isinstance(test_size, (int, float))
        or not 0 < test_size < 1
    ):
        raise ValueError("test_size must be between 0 and 1.")

    validation = validate_prediction_data(
        df=df,
        target_column=target_column,
        feature_columns=feature_columns,
        task_type=task_type,
    )

    usable_df = df.loc[
        df[target_column].notna(),
        feature_columns + [target_column],
    ].copy()

    X = usable_df[feature_columns]
    y = usable_df[target_column]

    if len(usable_df) < 10:
        raise ValueError(
            "At least 10 usable rows are required for this "
            "initial prediction implementation. Larger datasets "
            "are recommended for meaningful evaluation."
        )

    test_count = ceil(len(usable_df) * test_size)
    train_count = len(usable_df) - test_count

    if test_count < 2 or train_count < 2:
        raise ValueError(
            "The training and testing sets must each contain "
            "at least two samples."
        )

    stratify = None

    if task_type == "classification":
        class_counts = y.value_counts()

        if class_counts.min() < 2:
            raise ValueError(
                "Each classification class needs at least "
                "two observations for a stratified split."
            )

        if test_count < len(class_counts):
            raise ValueError(
                "Test set is too small to represent every class. "
                "Increase test_size or provide more data."
            )

        if train_count < len(class_counts):
            raise ValueError(
                "Training set is too small to represent every class. "
                "Provide more data or adjust test_size."
            )

        stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        validation,
    )


def train_regression_model(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    model_name: str = "linear_regression",
    test_size: float = 0.2,
) -> dict:
    """Train and evaluate a regression model."""

    supported_models = {
        "linear_regression": LinearRegression,
        "random_forest_regressor": RandomForestRegressor,
    }

    if model_name not in supported_models:
        raise ValueError(
            f"Unsupported regression model: {model_name}"
        )

    (
        X_train,
        X_test,
        y_train,
        y_test,
        validation,
    ) = _prepare_training_data(
        df=df,
        target_column=target_column,
        feature_columns=feature_columns,
        task_type="regression",
        test_size=test_size,
    )

    estimator = supported_models[model_name](
        **(
            {"n_estimators": 100, "random_state": 42}
            if model_name == "random_forest_regressor"
            else {}
        )
    )

    model = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessing_pipeline(X_train)),
            ("model", estimator),
        ]
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = evaluate_regression_model(
        y_true=y_test,
        y_pred=predictions,
    )

    return {
        "task_type": "regression",
        "model_name": model_name,
        "target_column": target_column,
        "feature_columns": feature_columns.copy(),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "removed_target_rows": validation["removed_target_rows"],
        "metrics": metrics,
        "actual_values": y_test.tolist(),
        "predicted_values": predictions.tolist(),
        "model": model,
        "warnings": [
            "Evaluation results depend on the dataset and split.",
            "A single train/test split may not represent future performance.",
        ],
    }


def train_classification_model(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    model_name: str = "logistic_regression",
    test_size: float = 0.2,
) -> dict:
    """Train and evaluate a classification model."""

    supported_models = {
        "logistic_regression": LogisticRegression,
        "random_forest_classifier": RandomForestClassifier,
    }

    if model_name not in supported_models:
        raise ValueError(
            f"Unsupported classification model: {model_name}"
        )

    (
        X_train,
        X_test,
        y_train,
        y_test,
        validation,
    ) = _prepare_training_data(
        df=df,
        target_column=target_column,
        feature_columns=feature_columns,
        task_type="classification",
        test_size=test_size,
    )

    estimator = supported_models[model_name](
        **(
            {
                "n_estimators": 100,
                "random_state": 42,
            }
            if model_name == "random_forest_classifier"
            else {
                "max_iter": 1000,
                "random_state": 42,
            }
        )
    )

    model = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessing_pipeline(X_train)),
            ("model", estimator),
        ]
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = evaluate_classification_model(
        y_true=y_test,
        y_pred=predictions,
    )

    return {
        "task_type": "classification",
        "model_name": model_name,
        "target_column": target_column,
        "feature_columns": feature_columns.copy(),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "removed_target_rows": validation["removed_target_rows"],
        "metrics": metrics,
        "actual_values": y_test.tolist(),
        "predicted_values": predictions.tolist(),
        "model": model,
        "warnings": [
            "Evaluation results depend on the dataset and split.",
            "A single train/test split may not represent future performance.",
            "Class-level metrics should be interpreted with the test sample size in mind.",
        ],
    }


def predict_values(
    model: Pipeline,
    input_data: pd.DataFrame,
) -> list:
    """Generate predictions using an already-trained pipeline."""

    if not isinstance(model, Pipeline):
        raise TypeError(
            "model must be a trained Scikit-learn Pipeline."
        )

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError(
            "input_data must be a pandas DataFrame."
        )

    if input_data.empty:
        raise ValueError("Prediction input is empty.")

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "The supplied model has not been fitted with named features."
        )

    expected_columns = model.feature_names_in_.tolist()

    missing_columns = [
        column for column in expected_columns
        if column not in input_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Prediction input is missing columns: {missing_columns}"
        )

    selected_input = input_data[expected_columns].copy()

    _validate_feature_types(
        selected_input,
        expected_columns,
    )

    predictions = model.predict(selected_input)

    return predictions.tolist()
