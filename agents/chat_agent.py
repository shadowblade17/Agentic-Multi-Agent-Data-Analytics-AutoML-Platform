import pandas as pd
from core.llm import get_llm

def chat_agent(state):
    df = state["df"]
    question = state.get("question", "").strip()
    if not question:
        raise ValueError("Enter a question for the AI Data Chat.")

    # Compute a compact context; exact numeric questions should use the SQL/Pandas tools.
    context = (
        f"Shape: {df.shape}\n"
        f"Columns and dtypes: {df.dtypes.astype(str).to_dict()}\n"
        f"Descriptive statistics:\n{df.describe(include='all').to_string()}\n"
        f"Sample rows:\n{df.head(8).to_string(index=False)}"
    )
    prompt = f"""You are a careful data analyst. Answer using only the supplied dataset context.
If the context does not contain enough information to answer exactly, say so and suggest a precise
calculation. Do not invent values. Explain findings clearly.

DATASET CONTEXT:
{context}

USER QUESTION:
{question}
"""
    response = get_llm().invoke(prompt)
    return {"result": response.content}
