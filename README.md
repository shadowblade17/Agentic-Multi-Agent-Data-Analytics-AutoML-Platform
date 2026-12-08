# 🤖 Agentic Multi-Agent Data Analytics & AutoML Platform

An AI-powered multi-agent data analytics platform designed to automate the complete data analysis and machine learning workflow. The platform uses specialized AI agents to perform data cleaning, exploratory data analysis (EDA), SQL querying, machine learning, automated model selection, and report generation.

It aims to simplify data analytics by enabling users to interact with datasets using natural language and intelligent AI agents.

## 🚀 Project Overview

Traditional data analysis involves multiple manual steps, including data preprocessing, exploratory analysis, visualization, model training, evaluation, and reporting.

This project introduces an **Agentic AI architecture** in which multiple specialized agents collaborate to automate these analytical tasks.

Each agent is responsible for a specific operation and works with other agents through a centralized workflow to deliver meaningful insights and analytical results.

## ✨ Key Features

- **Data Cleaning Agent:** Handles missing values, duplicate records, incorrect data types, and data inconsistencies.
- **EDA Agent:** Generates statistical summaries, identifies numerical and categorical columns, analyzes correlations, and explores data distributions.
- **Chat Agent:** Enables users to interact with datasets using natural language.
- **SQL Agent:** Converts natural language questions into SQL queries and retrieves meaningful insights.
- **Machine Learning Agent:** Performs model training, evaluation, and predictions using machine learning algorithms.
- **AutoML Agent:** Automates model selection and hyperparameter optimization to identify suitable machine learning models.
- **Report Generation Agent:** Generates analytical reports containing important findings, insights, and model evaluation results.
- **Multi-Agent Workflow:** Coordinates specialized agents to execute the complete data analytics pipeline.

## 🏗️ System Architecture

The platform follows a modular multi-agent architecture in which specialized agents collaborate through a centralized workflow.

```text
                       USER
                         |
                         v
                DATA UPLOAD / INPUT
                         |
                         v
                  CENTRAL WORKFLOW
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
        CLEANING       EDA AGENT   CHAT AGENT
         AGENT             |
             |             v
             |        DATA INSIGHTS
             |             |
             +-------------+
                         |
                +--------+--------+
                |                 |
                v                 v
             SQL AGENT         ML AGENT
                                  |
                                  v
                              AUTOML AGENT
                                  |
                                  v
                             REPORT AGENT
                                  |
                                  v
                           FINAL ANALYTICS
```

## 📂 Project Structure

```text
Agentic-Data-Analytics/
│
├── agents/
│   ├── __init__.py
│   ├── cleaning_agent.py
│   ├── eda_agent.py
│   ├── chat_agent.py
│   ├── sql_agent.py
│   ├── ml_agent.py
│   ├── automl_agent.py
│   ├── report_agent.py
│   └── workflow.py
│
├── core/
│   ├── __init__.py
│   ├── llm.py
│   └── data_ops.py
│
├── workflows/
│   └── __init__.py
│
├── data/
│   └── Sample datasets
│
├── outputs/
│   └── Generated reports and results
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| AI Architecture | Multi-Agent AI |
| LLM Integration | Groq API, Large Language Models |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Workflow Orchestration | LangGraph |
| Frontend | Streamlit |
| Database | SQLite, MySQL |
| Version Control | Git, GitHub |

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/shadowblade17/Agentic-Data-Analytics.git
```

### 2. Navigate to the Project Directory

```bash
cd Agentic-Data-Analytics
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file in the root directory and add your API key.

```env
GROQ_API_KEY=your_groq_api_key
```

Replace `your_groq_api_key` with your actual API key.

**Important:** Never upload your `.env` file or expose API keys on GitHub.

### 7. Run the Application

If your Streamlit entry point is `app.py`, execute:

```bash
streamlit run app.py
```

## 🔄 Multi-Agent Workflow

The platform is designed to execute the following analytical workflow:

1. **Dataset Upload:** Users upload CSV or Excel datasets.
2. **Data Cleaning:** The Cleaning Agent processes the dataset and handles data quality issues.
3. **Exploratory Data Analysis:** The EDA Agent generates descriptive statistics, identifies patterns, and analyzes relationships between variables.
4. **Natural Language Interaction:** The Chat Agent answers questions about the uploaded dataset.
5. **SQL Analysis:** The SQL Agent generates and executes relevant SQL queries.
6. **Machine Learning:** The ML Agent trains and evaluates machine learning models.
7. **Automated Machine Learning:** The AutoML Agent compares algorithms and identifies suitable models.
8. **Report Generation:** The Report Agent combines analytical results into a comprehensive report.

## 🎯 Project Objectives

- Automate repetitive data analytics tasks.
- Reduce manual effort in data preprocessing and analysis.
- Enable natural language interaction with structured datasets.
- Integrate machine learning into an automated analytics pipeline.
- Coordinate specialized AI agents for different analytical responsibilities.
- Generate meaningful insights and actionable analytical reports.
- Simplify the machine learning model development process.

## 📸 Application Screenshots

Screenshots of the application dashboard, data analysis results, and multi-agent workflow will be added here as development progresses.

<!-- Add screenshots when available:
![Dashboard](screenshots/dashboard.png)
![EDA Results](screenshots/eda.png)
![ML Results](screenshots/ml_results.png)
-->

## 📌 Project Status

**Status: Under Development**

The platform is being developed incrementally. Individual AI agents are organized as modular components, with additional capabilities and integrations planned as development progresses.

## 🔮 Future Enhancements

- Advanced LangGraph-based agent orchestration.
- Integration with multiple LLM providers.
- Interactive dashboards with advanced visualizations.
- Support for multiple datasets and database connections.
- Advanced predictive analytics and deep learning.
- RAG-based data documentation and knowledge retrieval.
- Automated PDF, CSV, and Excel report generation.
- Model explainability using SHAP and LIME.
- Cloud deployment and scalable execution.
- Real-time analytical insights and predictions.

## 👨‍💻 Author

**Shivam Chauhan**

- GitHub: [shadowblade17](https://github.com/shadowblade17)
- LinkedIn: [Shivam Chauhan](https://linkedin.com/in/shivam-chauhan-923285323/)

## 🤝 Contributing

Contributions, suggestions, and feedback are welcome.

If you would like to contribute:

1. Fork this repository.
2. Create a new feature branch.
3. Commit your changes.
4. Push the branch to GitHub.
5. Open a Pull Request.

## ⭐ Support

If you find this project interesting or useful, consider giving the repository a star ⭐ on GitHub.

---

**Built with Python, Artificial Intelligence, Machine Learning, and Multi-Agent Intelligence.**