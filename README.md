# 🤖 Agentic AI Data Analyst

An AI-powered, multi-agent data analytics system built using **Python, LangGraph, Groq, and Streamlit**. It automates the complete data analysis lifecycle, from data loading and cleaning to exploratory data analysis, SQL querying, machine learning, and automated report generation.

The system uses specialized AI agents coordinated by a Manager Agent to understand user requests and execute the appropriate analytical tasks.

## 🚀 Key Features

- **AI Manager Agent:** Understands natural-language instructions and coordinates specialized agents.
- **Automated Data Cleaning:** Detects and handles missing values, duplicate records, and inconsistent data.
- **Exploratory Data Analysis (EDA):** Generates descriptive statistics, correlation analysis, and meaningful insights.
- **AI-Powered SQL Agent:** Converts natural-language questions into SQL queries and executes them against the dataset.
- **Machine Learning:** Supports classification, regression, model evaluation, and predictions.
- **Interactive Visualizations:** Generates charts and graphs to explore data patterns and trends.
- **Automated PDF Reports:** Creates downloadable reports containing analysis results and AI-generated insights.
- **Interactive Dashboard:** Provides a user-friendly interface using Streamlit.

## 🏗️ Project Architecture

```text
Agentic_AI_Data_Analyst/
│
├── app.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
│
├── agents/
│   ├── __init__.py
│   ├── manager_agent.py
│   ├── cleaning_agent.py
│   ├── eda_agent.py
│   ├── sql_agent.py
│   ├── ml_agent.py
│   └── report_agent.py
│
├── tools/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── data_cleaner.py
│   ├── visualization.py
│   └── database.py
│
├── workflows/
│   ├── __init__.py
│   └── analyst_workflow.py
│
├── reports/
│
└── datasets/
```

## 🧠 Multi-Agent Workflow

The system follows a multi-agent architecture in which each agent has a specialized responsibility.

1. **User Input:** Uploads a dataset and submits an analytical request.
2. **Manager Agent:** Understands the request and selects the appropriate agent or workflow.
3. **Cleaning Agent:** Handles data-quality issues.
4. **EDA Agent:** Performs exploratory analysis and generates insights.
5. **SQL Agent:** Generates and executes SQL queries.
6. **ML Agent:** Trains machine learning models and generates predictions.
7. **Report Agent:** Collects results and generates a PDF report.
8. **Final Output:** Displays results, visualizations, predictions, and downloadable reports.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| AI/LLM | Groq API |
| Agent Framework | LangGraph |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Plotly, Matplotlib |
| Machine Learning | Scikit-learn |
| Database | SQLite |
| Report Generation | ReportLab |
| Environment Management | Python Virtual Environment |
| Version Control | Git and GitHub |

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/shadowblade17/Agentic-AI-Data-Analyst.git
```

### 2. Navigate to the project directory

```bash
cd Agentic_AI_Data_Analyst
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows CMD:**

```cmd
.venv\Scripts\activate.bat
```

### 5. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model
```

Get your API key from [Groq Console](https://console.groq.com/).

Never upload your actual `.env` file or API key to GitHub.

### 7. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 How to Use

1. Launch the Streamlit application.
2. Upload a CSV or Excel dataset.
3. Explore the dataset overview and statistical information.
4. Run automated data cleaning.
5. Generate exploratory data analysis and visualizations.
6. Ask questions about your dataset using natural language.
7. Generate SQL queries to retrieve specific information.
8. Train machine learning models and evaluate their performance.
9. Download the final PDF analytics report.

## 📁 Supported Dataset Formats

- CSV (`.csv`)
- Excel (`.xlsx`, `.xls`)

## 🔐 Security

- Store API credentials in environment variables.
- Exclude `.env` and virtual environments from Git.
- Validate uploaded datasets before processing.
- Restrict SQL execution to safe, read-only queries.
- Avoid exposing sensitive dataset information in logs or reports.

## 🔮 Future Enhancements

- Add autonomous multi-agent collaboration.
- Integrate Retrieval-Augmented Generation (RAG).
- Add support for PostgreSQL and MySQL.
- Implement advanced forecasting and time-series analysis.
- Add AI-powered automated feature engineering.
- Support larger datasets and optimized processing.
- Add interactive chat with persistent conversation history.
- Deploy the application on Streamlit Community Cloud or another cloud platform.

## 👨‍💻 Author

**Shivam Chauhan**

- GitHub: [@shadowblade17](https://github.com/shadowblade17)
- LinkedIn: [Shivam Chauhan](https://linkedin.com/in/shivam-chauhan-923285323/)

## ⭐ Support

If you find this project useful, consider giving it a ⭐ on GitHub!

---

**Built with Python, Groq, LangGraph, and Streamlit.**