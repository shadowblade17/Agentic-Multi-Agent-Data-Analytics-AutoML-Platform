
from pathlib import Path

folders = {
    "agents": [
        "__init__.py",
        "cleaning_agent.py",
        "eda_agent.py",
        "chat_agent.py",
        "sql_agent.py",
        "ml_agent.py",
        "automl_agent.py",
        "report_agent.py",
        "workflow.py"
    ],
    "core": [
        "__init__.py",
        "llm.py",
        "data_ops.py"
    ],
    "workflows": [
        "__init__.py"
    ]
}

# Create folders and Python files
for folder, files in folders.items():

    folder_path = Path(folder)
    folder_path.mkdir(exist_ok=True)

    for file in files:
        file_path = folder_path / file

        if not file_path.exists():
            file_path.write_text(
                '"""' + file.replace(".py", "") + ' module."""\n',
                encoding="utf-8"
            )
            print("Created:", file_path)
        else:
            print("Already exists:", file_path)

print("\nProject templates created successfully!")
