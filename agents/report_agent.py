"""report_agent module."""
from core.llm import get_llm

def report_agent(state):
    df = state["df"]
    result = state.get("result", {})
    context = f"Dataset shape: {df.shape}\nColumns: {df.columns.tolist()}\nDtypes: {df.dtypes.astype(str).to_dict()}\nAnalysis results: {result}"
    prompt = f"""Create a concise, professional data analysis report with these sections:
1. Executive Summary
2. Dataset Overview
3. Key Findings
4. Data Quality Observations
5. Recommendations
Do not invent statistics. If a result is unavailable, clearly say it was not calculated.

{context}
"""
    response = get_llm().invoke(prompt)
    return {"result": response.content}
