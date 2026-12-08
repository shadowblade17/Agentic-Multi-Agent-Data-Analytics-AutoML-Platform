
"""EDA Agent: Performs exploratory data analysis."""

import pandas as pd
import numpy as np

from core.data_ops import get_data_summary


def eda_agent(state):

    # Get dataset
    df = state["df"].copy()

    if df.empty:
        raise ValueError("Dataset is empty. Please upload a valid dataset.")

    # Identify numerical and categorical columns
    numeric_cols = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_cols = df.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    # Statistical summary
    stats_df = df.describe(include="all").replace(
        [np.inf, -np.inf], np.nan
    )

    stats = stats_df.astype(object).where(
        pd.notna(stats_df), None
    ).to_dict()

    # Correlation analysis
    if len(numeric_cols) >= 2:
        correlation_df = (
            df[numeric_cols]
            .corr()
            .round(3)
        )

        correlation = correlation_df.to_dict()

    else:
        correlation = {}

    # Dataset overview
    overview = get_data_summary(df)

    # Final result
    result = {
        "overview": overview,
        "statistics": stats,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "correlation": correlation
    }

    return {
        "df": df,
        "result": result
    }
