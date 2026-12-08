"""workflow module."""

from typing import TypedDict, Any

from langgraph.graph import StateGraph, START, END

# Import all agents
from agents.cleaning_agent import cleaning_agent
from agents.eda_agent import eda_agent
from agents.chat_agent import chat_agent
from agents.sql_agent import sql_agent
from agents.ml_agent import ml_agent
from agents.automl_agent import automl_agent
from agents.report_agent import report_agent


# Define workflow state
class AnalyticsState(TypedDict, total=False):

    df: Any
    task: str
    question: str
    target: str
    result: Any


# Register all agents
AGENTS = {

    "cleaning": cleaning_agent,

    "eda": eda_agent,

    "chat": chat_agent,

    "sql": sql_agent,

    "ml": ml_agent,

    "automl": automl_agent,

    "report": report_agent,

}


# Task router
def route_task(state: AnalyticsState):

    task = state.get("task", "")

    if task not in AGENTS:

        raise ValueError(
            f"Unknown task: {task}. "
            f"Available tasks: {', '.join(AGENTS.keys())}"
        )

    return task


# Build LangGraph workflow
def build_workflow():

    graph = StateGraph(AnalyticsState)

    # Add nodes
    for task_name, agent_function in AGENTS.items():

        graph.add_node(
            task_name,
            agent_function
        )

    # Conditional routing
    graph.add_conditional_edges(
        START,
        route_task,
        {
            task_name: task_name
            for task_name in AGENTS
        }
    )

    # Connect every agent to END
    for task_name in AGENTS:

        graph.add_edge(
            task_name,
            END
        )

    return graph.compile()


# Compile workflow
analytics_workflow = build_workflow()


# Execute workflow
def execute_workflow(
    df,
    task,
    question="",
    target=""
):

    if task not in AGENTS:

        raise ValueError(
            f"Unknown task: {task}. "
            f"Available tasks: {', '.join(AGENTS.keys())}"
        )

    initial_state = {

        "df": df.copy(),

        "task": task,

        "question": question,

        "target": target,

        "result": {}

    }

    response = analytics_workflow.invoke(
        initial_state
    )

    return response
