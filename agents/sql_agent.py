"""sql_agent module."""
import re
import sqlite3
import pandas as pd

BLOCKED = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|"
    r"PRAGMA|VACUUM|REINDEX|GRANT|REVOKE)\b",
    re.IGNORECASE,
)


def sql_agent(state):
    df = state["df"]
    query = state.get("question", "").strip()

    if not query:
        raise ValueError("Please enter a SQL query.")
    if ";" in query.rstrip(";"):
        raise ValueError("Only one SQL statement is allowed.")
    if not re.match(r"^(SELECT|WITH)\b", query, re.IGNORECASE):
        raise ValueError("Only SELECT or WITH queries are allowed.")
    if BLOCKED.search(query):
        raise ValueError("Unsafe SQL operation detected.")

    connection = sqlite3.connect(":memory:")
    try:
        safe_df = df.copy()
        safe_df.columns = [str(col) for col in safe_df.columns]
        safe_df.to_sql("data", connection, index=False, if_exists="replace")

        # Execute once; cursor contains both the rows and column metadata.
        cursor = connection.execute(query)
        rows = cursor.fetchall()
        columns = [item[0] for item in cursor.description] if cursor.description else []

        result_df = pd.DataFrame(rows, columns=columns)
        return {
            "result": {
                "query": query,
                "columns": columns,
                "rows": result_df.to_dict(orient="records"),
            }
        }
    finally:
        connection.close()
