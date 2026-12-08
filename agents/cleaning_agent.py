"""cleaning_agent module."""
from core.data_ops import clean_dataset

def cleaning_agent(state):
    df = state["df"]
    cleaned = clean_dataset(df)
    result = {
        "message": "Data cleaning completed.",
        "original_rows": int(len(df)),
        "cleaned_rows": int(len(cleaned)),
        "original_columns": int(len(df.columns)),
        "cleaned_columns": int(len(cleaned.columns)),
        "missing_before": int(df.isna().sum().sum()),
        "missing_after": int(cleaned.isna().sum().sum()),
        "duplicates_before": int(df.duplicated().sum()),
        "duplicates_after": int(cleaned.duplicated().sum())
    }
    return {"df": cleaned, "result": result}
