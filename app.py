import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from core.data_ops import load_dataset
from agents.workflow import execute_workflow


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Agentic Data Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("🤖 Agentic Data Analytics System")
st.write(
    "An AI-powered multi-agent platform for automated data analysis."
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Analytics Control Center")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel Dataset",
    type=["csv", "xlsx", "xls"]
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def display_ml_results(result):
    """Display results returned by ml_agent.py."""

    st.subheader("🧠 Machine Learning Results")

    st.write("**Target column:**", result.get("target", "Not available"))
    st.write("**Task type:**", result.get("task_type", "Not available"))
    st.write("**Model:**", result.get("model_name", "Not available"))

    col1, col2 = st.columns(2)
    col1.metric("Training Samples", result.get("train_samples", 0))
    col2.metric("Testing Samples", result.get("test_samples", 0))

    metrics = result.get("metrics", {})

    st.subheader("Model Evaluation")

    if "accuracy" in metrics:
        st.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")

    if "mae" in metrics:
        st.metric("Mean Absolute Error (MAE)", metrics["mae"])

    if "mse" in metrics:
        st.metric("Mean Squared Error (MSE)", metrics["mse"])

    if "rmse" in metrics:
        st.metric("Root Mean Squared Error (RMSE)", metrics["rmse"])

    if "r2_score" in metrics:
        st.metric("R² Score", metrics["r2_score"])

    if "classification_report" in metrics:
        st.subheader("Classification Report")
        report_df = pd.DataFrame(metrics["classification_report"]).transpose()
        st.dataframe(report_df, width="stretch")

    removed_ids = result.get("removed_id_columns", [])
    if removed_ids:
        st.info("Removed ID columns: " + ", ".join(removed_ids))

    predictions = result.get("predictions")
    if predictions is not None:
        prediction_df = pd.DataFrame({"Prediction": predictions})
        st.subheader("Sample Predictions")
        st.dataframe(prediction_df.head(100), width="stretch")

        st.download_button(
            "Download Predictions",
            data=prediction_df.to_csv(index=False),
            file_name="ml_predictions.csv",
            mime="text/csv"
        )


def display_automl_results(result):
    """Display results returned by automl_agent.py."""

    st.subheader("🏆 AutoML Results")

    st.write("**Target column:**", result.get("target", "Not available"))
    st.success(f"Best Model: {result.get('best_model', 'Not available')}")

    col1, col2 = st.columns(2)
    col1.metric("Training Samples", result.get("train_samples", 0))
    col2.metric("Testing Samples", result.get("test_samples", 0))

    comparison = result.get("comparison", [])

    if comparison:
        st.subheader("Model Comparison")
        comparison_df = pd.DataFrame(comparison)
        st.dataframe(comparison_df, width="stretch")

        # Plot model scores if a recognizable score column exists.
        possible_score_columns = [
            "cv_accuracy",
            "cross_validation_accuracy",
            "accuracy",
            "cv_score"
        ]
        score_column = next(
            (column for column in possible_score_columns
             if column in comparison_df.columns),
            None
        )

        possible_name_columns = ["model", "model_name", "name"]
        name_column = next(
            (column for column in possible_name_columns
             if column in comparison_df.columns),
            None
        )

        if score_column and name_column:
            chart_df = comparison_df[[name_column, score_column]].copy()
            chart_df[score_column] = pd.to_numeric(
                chart_df[score_column], errors="coerce"
            )
            chart_df = chart_df.dropna()

            if not chart_df.empty:
                fig = px.bar(
                    chart_df,
                    x=name_column,
                    y=score_column,
                    title="AutoML Model Performance Comparison",
                    text_auto=".3f"
                )
                st.plotly_chart(fig, width="stretch")
    else:
        st.info("No model comparison data was returned.")

    st.caption(
        "AutoML selects the best model according to the evaluation "
        "criterion implemented in automl_agent.py."
    )


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

if uploaded_file:

    try:
        # Load dataset
        df = load_dataset(uploaded_file)

        # Clear previous agent results when a different upload is selected.
        dataset_signature = (
            uploaded_file.name,
            uploaded_file.size
        )

        if st.session_state.get("dataset_signature") != dataset_signature:
            st.session_state.pop("agent_result", None)
            st.session_state.pop("agent_task", None)
            st.session_state["dataset_signature"] = dataset_signature

        st.success("Dataset uploaded successfully!")

        # --------------------------------------------------
        # DATASET OVERVIEW
        # --------------------------------------------------

        st.header("📊 Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Rows", df.shape[0])
        col2.metric("Total Columns", df.shape[1])
        col3.metric("Missing Values", int(df.isnull().sum().sum()))
        col4.metric("Duplicate Rows", int(df.duplicated().sum()))

        # --------------------------------------------------
        # DATASET PREVIEW
        # --------------------------------------------------

        st.subheader("Dataset Preview")

        with st.expander("View Dataset", expanded=True):
            st.dataframe(df.head(100), width="stretch")

        # --------------------------------------------------
        # COLUMN INFORMATION
        # --------------------------------------------------

        with st.expander("Column Information"):
            info = pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isnull().sum().values
            })
            st.dataframe(info, width="stretch")

        st.divider()

        # --------------------------------------------------
        # AGENT SELECTION
        # --------------------------------------------------

        st.sidebar.subheader("Select AI Agent")

        task_options = {
            "Data Cleaning": "cleaning",
            "Exploratory Data Analysis": "eda",
            "AI Data Chat": "chat",
            "SQL Query Agent": "sql",
            "Machine Learning": "ml",
            "AutoML Model Comparison": "automl",
            "Generate Report": "report"
        }

        selected_task = st.sidebar.selectbox(
            "Choose task",
            list(task_options.keys())
        )

        task = task_options[selected_task]

        question = ""
        target = ""

        # --------------------------------------------------
        # CHAT INPUT
        # --------------------------------------------------

        if task == "chat":
            question = st.text_area(
                "Ask a question about your dataset",
                placeholder="Example: What are the important insights?"
            )

        # --------------------------------------------------
        # SQL INPUT
        # --------------------------------------------------

        elif task == "sql":
            question = st.text_area(
                "Enter SQL Query",
                value="SELECT * FROM data LIMIT 10;"
            )

        # --------------------------------------------------
        # ML / AUTOML INPUT
        # --------------------------------------------------

        elif task in ["ml", "automl"]:
            target = st.selectbox(
                "Select Prediction Target",
                df.columns.tolist()
            )

            if task == "ml":
                st.caption(
                    "ML Agent trains one predefined Random Forest model "
                    "and evaluates it."
                )
            else:
                st.caption(
                    "AutoML compares multiple classification models "
                    "and selects the best-performing model."
                )

        st.divider()

        # --------------------------------------------------
        # RUN AGENT
        # --------------------------------------------------

        if st.button(
            "🚀 Run AI Agent",
            type="primary",
            width="stretch"
        ):

            if task in ["chat", "sql"] and not question.strip():
                st.warning("Please enter your question or SQL query.")

            elif task in ["ml", "automl"] and not target:
                st.warning("Please select a target column.")

            else:
                with st.spinner("AI Agent is working..."):
                    try:
                        response = execute_workflow(
                            df=df,
                            task=task,
                            question=question,
                            target=target
                        )

                        result = response.get("result", {})

                        st.session_state["agent_result"] = result
                        st.session_state["agent_task"] = task

                        st.success(
                            "Agent execution completed successfully!"
                        )

                    except Exception as error:
                        st.error(f"Agent execution error: {error}")

        # --------------------------------------------------
        # DISPLAY AGENT RESULTS
        # --------------------------------------------------

        if "agent_result" in st.session_state:
            result = st.session_state["agent_result"]
            result_task = st.session_state["agent_task"]

            st.divider()
            st.header("📈 Agent Results")

            # ==============================================
            # DATA CLEANING AGENT
            # ==============================================

            if result_task == "cleaning":
                st.subheader("🧹 Cleaning Results")

                if isinstance(result, dict):
                    for key, value in result.items():
                        st.write(
                            f"**{key.replace('_', ' ').title()}:** {value}"
                        )
                else:
                    st.write(result)

            # ==============================================
            # EDA AGENT
            # ==============================================

            elif result_task == "eda":
                st.subheader("📊 Exploratory Data Analysis")

                overview = result.get("overview", {})

                c1, c2, c3 = st.columns(3)
                c1.metric("Rows", overview.get("rows", 0))
                c2.metric("Columns", overview.get("columns", 0))
                c3.metric("Duplicates", overview.get("duplicates", 0))

                statistics = result.get("statistics")
                if statistics is not None:
                    st.subheader("Statistical Summary")
                    st.dataframe(
                        pd.DataFrame(statistics),
                        width="stretch"
                    )

                numeric_columns = result.get("numeric_columns", [])

                if len(numeric_columns) >= 2:
                    st.subheader("🔥 Correlation Heatmap")

                    corr = df[numeric_columns].corr()

                    fig = go.Figure(
                        data=go.Heatmap(
                            z=corr.values,
                            x=corr.columns.tolist(),
                            y=corr.index.tolist(),
                            colorscale="Viridis",
                            zmin=-1,
                            zmax=1,
                            text=corr.round(2).values,
                            texttemplate="%{text}",
                            hoverongaps=False
                        )
                    )

                    fig.update_layout(
                        title="Feature Correlation Analysis",
                        height=600,
                        xaxis_title="Features",
                        yaxis_title="Features"
                    )

                    st.plotly_chart(fig, width="stretch")

                else:
                    st.info(
                        "At least two numerical columns are required "
                        "for correlation analysis."
                    )

                if numeric_columns:
                    st.subheader("📈 Distribution Analysis")

                    selected_column = st.selectbox(
                        "Select Numerical Column",
                        numeric_columns,
                        key="eda_distribution_column"
                    )

                    fig = px.histogram(
                        df,
                        x=selected_column,
                        title=f"Distribution of {selected_column}",
                        marginal="box"
                    )

                    st.plotly_chart(fig, width="stretch")

            # ==============================================
            # AI CHAT AGENT
            # ==============================================

            elif result_task == "chat":
                st.subheader("🤖 AI Data Analyst Response")
                st.markdown(result if isinstance(result, str) else str(result))

            # ==============================================
            # SQL AGENT
            # ==============================================

            elif result_task == "sql":
                st.subheader("🗄️ SQL Query Results")

                rows = result.get("rows", [])
                columns = result.get("columns", [])

                sql_df = pd.DataFrame(rows, columns=columns)

                st.dataframe(sql_df, width="stretch")

                st.download_button(
                    "Download SQL Results",
                    data=sql_df.to_csv(index=False),
                    file_name="sql_results.csv",
                    mime="text/csv"
                )

            # ==============================================
            # MACHINE LEARNING AGENT
            # ==============================================

            elif result_task == "ml":
                display_ml_results(result)

            # ==============================================
            # AUTOML AGENT
            # ==============================================

            elif result_task == "automl":
                display_automl_results(result)

            # ==============================================
            # REPORT AGENT
            # ==============================================

            elif result_task == "report":
                st.subheader("📄 AI Analytics Report")

                report_text = (
                    result if isinstance(result, str) else str(result)
                )
                st.markdown(report_text)

                st.download_button(
                    "Download Analytics Report",
                    data=report_text,
                    file_name="analytics_report.md",
                    mime="text/markdown"
                )

    except Exception as error:
        st.error(f"Dataset loading error: {error}")

# --------------------------------------------------
# NO DATASET UPLOADED
# --------------------------------------------------

else:
    st.info("Upload a CSV or Excel dataset to get started.")

    st.markdown("""
    ### Available Features

    - 🧹 Automated Data Cleaning
    - 📊 Exploratory Data Analysis
    - 🤖 AI-Powered Dataset Chat
    - 🗄️ SQL Query Execution
    - 🧠 Machine Learning
    - 🏆 AutoML Model Comparison
    - 📄 AI Report Generation
    """)
