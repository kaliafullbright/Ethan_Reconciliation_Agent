[README.md](https://github.com/user-attachments/files/36251845/README.md)
# Ethan: Excel Reconciliation Agent

Ethan is an AI agent for Sprout, a fictional financial planning firm. It reconciles a
general ledger export against a reporting file, finds the records that need a human
to look at them, and explains why using the company's reconciliation documents.

Built with Python, Streamlit, LangChain, OpenAI (gpt-4o-mini) and a FAISS vector store.

## What Ethan can do

| Ask something like | What Ethan uses |
|---|---|
| "Reconcile the two files" | `match_records` tool: matches on Transaction ID and labels every record as exact match, within tolerance, amount mismatch, date mismatch, duplicate, or unmatched |
| "What are the biggest differences?" | `summarize_exceptions` tool: counts, dollar totals and largest differences |
| "Give me an Excel report" | `export_exceptions` tool: Excel file with a Summary tab and an Exceptions tab with a likely reason for each item |
| "Is the reporting file clean?" | `validate_and_clean` tool: checks columns and standardizes IDs, dates and amounts |
| "What is our tolerance rule?" | RAG (`search_documents`): searches the policy, exception guide and last month's notes |

In the app you can also upload your own two Excel files, filter the exceptions table by type,
and download the report.

## Project files

| File / folder | What it is |
|---|---|
| `app.py` | Streamlit interface (chat, uploads, exceptions table, download) |
| `agent.py` | The agent: system prompt and the loop that calls the LLM and runs tools |
| `tools.py` | The 4 reconciliation tools (pandas), made into tools with LangChain's `@tool` |
| `rag.py` | Loads the FAISS index and searches it (`search_documents` tool) |
| `rag_step_1_build_index.py` | Builds the FAISS index from the PDFs (run once) |
| `generate_data.py` | Creates the synthetic Excel data with planted exceptions |
| `data/` | `general_ledger.xlsx`, `reporting_file.xlsx`, and `answer_key.xlsx` (the correct category for every record) |
| `rag_files/` | The 3 company documents (PDF) used for RAG |
| `faiss_index/` | The saved vector store built from `rag_files/` |
| `images/` | Logo and icon |

## How to run it on your computer

1. Clone the repo and open the folder.
2. Create and activate a virtual environment, then install the packages:
   ```
   pip install -r requirements.txt
   ```
3. Create a file named `.env` in the project folder containing your OpenAI key:
   ```
   OPENAI_API_KEY=your-key-here
   ```
   (`.env` is listed in `.gitignore`, so it is never uploaded.)
4. Start the app:
   ```
   streamlit run app.py
   ```

The terminal shows each question, the tools called with their inputs, what each tool
returned, and the document chunks retrieved.

### Optional

- Rebuild the data: `python generate_data.py`
- Rebuild the FAISS index after changing a PDF: `python rag_step_1_build_index.py`
- Try the tools without the chatbot: `python tools.py`

## Deployment

The app is deployed on Streamlit Community Cloud. The OpenAI key is stored in the app's
Streamlit secrets as `OPENAI_API_KEY`, never in the code or the repo.

## Testing

`data/answer_key.xlsx` lists the correct category for all 1,025 transactions. The
`match_records` tool agrees with it on every transaction (815 exact matches, 60 within
tolerance, 40 amount mismatches, 40 date mismatches, 20 duplicates, 25 unmatched in each file).
