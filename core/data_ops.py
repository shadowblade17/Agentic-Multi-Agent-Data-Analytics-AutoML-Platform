"""data_ops module."""
from pathlib import Path
import numpy as np
import pandas as pd

def load_dataset(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        try:
            return pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="latin-1")
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    raise ValueError("Upload a CSV or Excel file.")

def get_data_summary(df):
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.astype(str).tolist(),
        "missing_values": {str(k): int(v) for k, v in df.isna().sum().items()},
        "duplicates": int(df.duplicated().sum()),
        "data_types": {str(k): str(v) for k, v in df.dtypes.items()}
    }

def clean_dataset(df):
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.dropna(axis=1, how="all")

    # Convert common numeric-looking object columns without forcing IDs to numeric.
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        if col.lower().replace(" ", "").replace("_", "") in {
            "totalcharges", "monthlycharges", "tenure", "quantity", "price", "amount"
        }:
            cleaned[col] = pd.to_numeric(cleaned[col].replace(r"^\s*$", np.nan, regex=True), errors="coerce")

    numeric_cols = cleaned.select_dtypes(include=np.number).columns
    for col in numeric_cols:
        median = cleaned[col].median()
        if pd.notna(median):
            cleaned[col] = cleaned[col].fillna(median)

    categorical_cols = cleaned.select_dtypes(include=["object", "category", "string"]).columns
    for col in categorical_cols:
        modes = cleaned[col].mode(dropna=True)
        if not modes.empty:
            cleaned[col] = cleaned[col].fillna(modes.iloc[0])
    return cleaned
