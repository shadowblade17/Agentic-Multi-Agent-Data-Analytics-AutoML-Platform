"""ml_agent module."""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def ml_agent(state):

    df = state["df"].copy()
    target = state.get("target")

    # Validate dataset
    if df.empty:
        raise ValueError("Dataset is empty.")

    if not target or target not in df.columns:
        raise ValueError("Please select a valid target column.")

    # Remove rows with missing target
    df = df.dropna(subset=[target])

    if len(df) < 10:
        raise ValueError("At least 10 rows are required for ML.")

    # Separate features and target
    X = df.drop(columns=[target])
    y = df[target]

    # Remove ID columns
    id_columns = [
        col for col in X.columns
        if col.lower() in ["id", "index", "row_id", "customerid", "customer_id"]
    ]

    X = X.drop(columns=id_columns)

    if X.shape[1] == 0:
        raise ValueError("No usable feature columns found.")

    # Detect classification or regression
    if (
        y.dtype == "object"
        or y.dtype == "bool"
        or y.nunique() <= 15
    ):
        task_type = "classification"

        if y.nunique() < 2:
            raise ValueError("Classification requires at least 2 target classes.")

        if y.value_counts().min() < 2:
            raise ValueError(
                "Each target class must contain at least 2 rows."
            )

        if y.nunique() > 15:
            raise ValueError("Too many target classes.")

    else:
        task_type = "regression"

    # Convert numeric-like columns
    for col in X.columns:
        if X[col].dtype == "object":
            converted = pd.to_numeric(X[col], errors="coerce")

            if converted.notna().sum() >= len(X) * 0.8:
                X[col] = converted

    # Identify column types
    numeric_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Preprocessing
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    # Select model
    if task_type == "classification":

        if y.nunique() > 15:
            raise ValueError("This basic ML agent supports up to 15 classes.")

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        )

    else:
        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )

    # Complete ML pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Split dataset
    stratify = y if task_type == "classification" else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify
    )

    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions
    predictions = pipeline.predict(X_test)

    # Evaluation
    if task_type == "classification":

        metrics = {
            "accuracy": round(
                accuracy_score(y_test, predictions), 4
            ),
            "classification_report": classification_report(
                y_test,
                predictions,
                zero_division=0,
                output_dict=True
            )
        }

    else:

        metrics = {
            "mae": round(
                mean_absolute_error(y_test, predictions), 4
            ),
            "mse": round(
                mean_squared_error(y_test, predictions), 4
            ),
            "rmse": round(
                np.sqrt(mean_squared_error(y_test, predictions)), 4
            ),
            "r2_score": round(
                r2_score(y_test, predictions), 4
            )
        }

    return {
        "df": df,
        "result": {
            "task_type": task_type,
            "target": target,
            "model_name": type(model).__name__,
            "metrics": metrics,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "removed_id_columns": id_columns,
            "predictions": predictions.tolist()
        }
    }
