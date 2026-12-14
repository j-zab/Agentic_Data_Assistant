# Agentic_Data_Assistant


# SymbioVector Natural-Language SQL

A local natural-language database assistant for querying the SymbioVector
Microsoft SQL Server database using Ollama.

## Architecture

```text
natural-language-sql/
├── frontend/
│   └── app.py
├── backend/
│   ├── llm.py
│   ├── sql_generator.py
│   ├── sql_executor.py
│   └── response_generator.py
├── database/
│   ├── connection.py
│   └── schema.py
├── prompts/
│   ├── sql_prompt.txt
│   └── response_prompt.txt
├── config/
│   └── settings.py
├── .env.example
├── README.md
└── requirements.txt
```

## 1. Install Ollama and the local model

```cmd
ollama pull qwen3:8b
```

Check it:

```cmd
ollama list
```

Test it:

```cmd
ollama run qwen3:8b
```

## 2. Install Microsoft ODBC Driver 18 for SQL Server

Install Microsoft's ODBC Driver 18 for SQL Server on Windows if it is not
already installed.

## 3. Create a Python environment

From the project directory:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Configure the database

Copy:

```text
.env.example
```

to:

```text
.env
```

Then edit `.env` with your actual SymbioVector database connection details.

For production, use a SQL Server account with SELECT-only access.

## 5. Start Ollama

Ollama normally runs in the background on Windows. If necessary:

```cmd
ollama serve
```

## 6. Run the application

From the project root:

```cmd
streamlit run frontend/app.py
```

Open the local Streamlit address shown in the terminal.

## Example questions

- How many mosquito collections were made by county in 2026?
- Which mosquito species were most frequently collected?
- How many pools tested positive for West Nile virus by month?
- Show the number of positive pools by trap type.
- What were the top collection locations during the last 30 days?

The actual questions that work depend on the real SymbioVector schema.

## Safety

The application performs application-level checks that reject common
data-changing SQL commands. This is not enough by itself.

The database account used by this application should have read-only permissions.
