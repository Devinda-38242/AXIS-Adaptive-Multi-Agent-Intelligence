
from math import ceil, sqrt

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


def validate_prediction_data(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    task_type: str,
) -> dict:
    """
    Validate a dataset before training a prediction model.

    Feature columns must be selected explicitly so that
    identifier columns can be excluded intentionally.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if not target_column:
        raise ValueError("A target column must be specified.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist."
        )

    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError(
            "At least one feature column must be specified."
        )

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

    
    unsupported_columns = [
        column
        for column in feature_columns
        if not (
            pd.api.types.is_numeric_dtype(df[column])
            or pd.api.types.is_bool_dtype(df[column])
            or pd.api.types.is_object_dtype(df[column])
            or pd.api.types.is_categorical_dtype(df[column])
            or pd.api.types.is_string_dtype(df[column])
        )
    ]

    if unsupported_columns:
        raise ValueError(
            "Unsupported feature data types in columns: "
            f"{unsupported_columns}"
        )


    if unsupported_columns:
        raise ValueError(
            "Unsupported feature data types in columns: "
            f"{unsupported_columns}"
        )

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

        if not np.isfinite(target.to_numpy(dtype=float)).all():
            raise ValueError(
                "Regression target contains infinite values."
            )

    elif target.nunique() < 2:
        raise ValueError(
            "Classification requires at least two target classes."
        )

    return {
        "target_column": target_column,
        "feature_columns": feature_columns,
        "task_type": task_type,
        "total_rows": len(df),
        "usable_rows": int(usable_rows.sum()),
        "removed_target_rows": int((~usable_rows).sum()),
        "feature_count": len(feature_columns),
    }


def _build_preprocessing_pipeline(
    X: pd.DataFrame,
) -> ColumnTransformer:
    """Build preprocessing that is fitted only on training data."""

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

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_classification_model(
    y_true,
    y_pred,
) -> dict:
    """Calculate standard classification evaluation metrics."""

    labels = sorted(
        set(pd.Series(y_true).tolist())
        | set(pd.Series(y_pred).tolist()),
        key=str,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=labels,
        ).tolist(),
        "class_labels": [str(label) for label in labels],
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
    }


def _prepare_training_data(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    task_type: str,
    test_size: float,
) -> tuple:
    """Validate and split data into training and testing sets."""

    if not 0 < test_size < 1:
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
        "feature_columns": feature_columns,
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
        "feature_columns": feature_columns,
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
        raise TypeError("model must be a trained Scikit-learn Pipeline.")

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("input_data must be a pandas DataFrame.")

    if input_data.empty:
        raise ValueError("Prediction input is empty.")

    expected_columns = model.feature_names_in_.tolist()

    missing_columns = [
        column for column in expected_columns
        if column not in input_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Prediction input is missing columns: {missing_columns}"
        )

    predictions = model.predict(input_data[expected_columns])

    return predictions.tolist()
