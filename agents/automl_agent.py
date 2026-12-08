"""automl_agent module."""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


ID_NAMES = {
    "id",
    "index",
    "row_id",
    "customerid",
    "customer_id"
}


def automl_agent(state):

    # 1. Load dataset
    df = state["df"].copy()

    target = state.get("target")

    if not target or target not in df.columns:
        raise ValueError("Choose a valid target column.")

    # 2. Remove missing target rows
    df = df.dropna(subset=[target])

    if len(df) < 20:
        raise ValueError(
            "AutoML needs at least 20 labelled rows."
        )

    y = df[target]

    # 3. Validate classification target
    if y.nunique() < 2 or y.nunique() > 30:
        raise ValueError(
            "Supports classification targets "
            "with 2 to 30 classes."
        )

    counts = y.value_counts()

    if counts.min() < 2:
        raise ValueError(
            "Each target class needs at least two records."
        )

    # 4. Separate features and target
    X = df.drop(columns=[target])

    # 5. Remove identifier columns
    removed = [
        col for col in X.columns
        if str(col).strip().lower() in ID_NAMES
    ]

    X = X.drop(columns=removed)

    if X.empty:
        raise ValueError("No feature columns remain.")

    # 6. Handle infinite values
    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # 7. Convert numeric-like object columns
    for col in X.select_dtypes(
        include=["object", "string"]
    ).columns:

        non_null = X[col].notna().sum()

        converted = pd.to_numeric(
            X[col],
            errors="coerce"
        )

        if (
            non_null > 0
            and converted.notna().sum()
            >= max(5, int(0.8 * non_null))
        ):
            X[col] = converted

    # 8. Identify numerical and categorical columns
    numeric = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    # 9. Numerical preprocessing
    steps = []

    if numeric:

        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ])

        steps.append(
            ("num", numeric_pipeline, numeric)
        )

    # 10. Categorical preprocessing
    if categorical:

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore")
            )
        ])

        steps.append(
            ("cat", categorical_pipeline, categorical)
        )

    if not steps:
        raise ValueError(
            "No usable feature columns found."
        )

    prep = ColumnTransformer(steps)

    # 11. Train-test split validation
    n_classes = y.nunique()
    test_size = max(
        int(np.ceil(0.2 * len(y))),
        n_classes
    )

    if test_size >= len(y):
        raise ValueError(
            "Not enough rows for a stratified train-test split."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    # 12. Define ML models
    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                random_state=42,
                class_weight="balanced"
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=120,
                random_state=42,
                class_weight="balanced"
            ),

        "Gradient Boosting":
            GradientBoostingClassifier(
                random_state=42
            )
    }

    # 13. Cross-validation
    min_train_class = int(
        y_train.value_counts().min()
    )

    cv = min(5, min_train_class)

    if cv < 2:
        raise ValueError(
            "Insufficient training samples per class for cross-validation."
        )

    records = []
    fitted = {}

    # 14. Train and evaluate models
    for name, estimator in models.items():

        pipe = Pipeline([
            ("preprocessor", prep),
            ("model", estimator)
        ])

        scores = cross_val_score(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring="accuracy"
        )

        pipe.fit(
            X_train,
            y_train
        )

        pred = pipe.predict(X_test)

        records.append({

            "model": name,

            "cv_accuracy": round(
                float(scores.mean()), 4
            ),

            "test_accuracy": round(
                float(accuracy_score(y_test, pred)), 4
            ),

            "precision_weighted": round(
                float(precision_score(
                    y_test,
                    pred,
                    average="weighted",
                    zero_division=0
                )), 4
            ),

            "recall_weighted": round(
                float(recall_score(
                    y_test,
                    pred,
                    average="weighted",
                    zero_division=0
                )), 4
            ),

            "f1_weighted": round(
                float(f1_score(
                    y_test,
                    pred,
                    average="weighted",
                    zero_division=0
                )), 4
            )
        })

        fitted[name] = pipe

    # 15. Sort models by CV accuracy
    records = sorted(
        records,
        key=lambda x: x["cv_accuracy"],
        reverse=True
    )

    # 16. Select best model
    best = records[0]

    best_pipeline = fitted[best["model"]]

    # 17. Return results
    return {

        "result": {

            "target": target,

            "task_type": "Classification",

            "best_model": best["model"],

            "comparison": records,

            "train_samples": len(X_train),

            "test_samples": len(X_test),

            "removed_id_columns": removed,

            "best_pipeline": best_pipeline
        }
    }
