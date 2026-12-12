# tools.py
# The 4 tools Ethan can use. Each tool is a normal Python function.
# The LLM decides WHEN to call a tool; the tool does the actual work
# (reading Excel, matching, math), which an LLM can't do reliably on its own.
#
# The @tool decorator (from LangChain) turns a normal function into a tool the LLM
# can call. LangChain reads the function's NAME, DOCSTRING and TYPED INPUTS and
# sends them to the LLM so it knows what the tool does and how to call it.
#
# Every tool returns TEXT (a string), because the result is sent back to the LLM.
# If something goes wrong, the tool returns an error message instead of crashing,
# so the LLM can explain the problem to the user.

import os
import pandas as pd
from langchain.tools import tool

# The two files use different column names. This dictionary translates
# any name we know about into one standard name.
COLUMN_NAMES = {
    "Transaction_ID": "Transaction_ID",
    "Txn ID": "Transaction_ID",
    "Date": "Date",
    "Posting_Date": "Date",
    "Account": "Account",
    "GL Account": "Account",
    "Amount": "Amount",
    "Amount (USD)": "Amount",
}

REQUIRED_COLUMNS = ["Transaction_ID", "Date", "Account", "Amount"]

# match_records saves its results here so the other tools can use them
# without matching everything again.
latest_results = None


# ---------- Helper (not a tool): load one file and clean it ----------

def load_and_clean(file_path: str) -> pd.DataFrame:
    """Read an Excel file and put it in a standard format. Used by the tools below."""
    df = pd.read_excel(file_path)

    # Rename columns to the standard names (unknown columns are left alone).
    df = df.rename(columns=COLUMN_NAMES)

    # Stop early if a required column is missing.
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            raise ValueError(f"The file {file_path} is missing the required column '{column}'.")

    # IDs: remove spaces, make capital letters, and always use the TXN- format.
    df["Transaction_ID"] = df["Transaction_ID"].astype(str).str.strip().str.upper()
    df["Transaction_ID"] = df["Transaction_ID"].str.replace("-", "").str.replace("TXN", "TXN-")

    # Dates: turn text like "11/05/2026" into real dates. Bad dates become empty (NaT).
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Amounts: remove "$" and "," then turn the text into numbers. Bad amounts become empty (NaN).
    df["Amount"] = df["Amount"].astype(str).str.replace("$", "").str.replace(",", "")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")

    # Accounts: store as text so 1000 and "1000" count as the same account.
    df["Account"] = df["Account"].astype(str)

    return df


# ---------- Tool 1 ----------

@tool
def validate_and_clean(file_path: str) -> str:
    """
    Check one Excel file for the required columns (Transaction ID, Date, Account, Amount)
    and report how its IDs, dates and amounts were standardized.

    Use this when the user wants to check or preview a single file before reconciling.
    Do NOT use this to compare two files; use match_records for that.
    """
    if not os.path.exists(file_path):
        return f"Error: I could not find a file at '{file_path}'."

    try:
        df = load_and_clean(file_path)
    except ValueError as error:
        return f"Error: {error}"
    except Exception as error:
        return f"Error: could not read '{file_path}' as an Excel file ({error})."

    bad_dates = df["Date"].isna().sum()
    bad_amounts = df["Amount"].isna().sum()
    repeated_ids = df["Transaction_ID"].duplicated().sum()

    report = f"File: {file_path}\n"
    report += f"Rows: {len(df)}\n"
    report += "All required columns found: Transaction_ID, Date, Account, Amount.\n"
    report += "IDs standardized to the TXN-123456 format, dates to real dates, amounts to numbers.\n"
    report += f"Dates that could not be read: {bad_dates}\n"
    report += f"Amounts that could not be read: {bad_amounts}\n"
    report += f"Transaction IDs that appear more than once: {repeated_ids}\n"
    report += f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}\n"
    report += f"Total amount: ${df['Amount'].sum():,.2f}"
    return report


# ---------- Tool 2 ----------

@tool
def match_records(gl_file: str, report_file: str,
                  dollar_tolerance: float = 5.0, percent_tolerance: float = 1.0) -> str:
    """
    Reconcile the general ledger file against the reporting file. Matches records on
    Transaction ID and labels each one: exact_match, within_tolerance, amount_mismatch,
    date_mismatch, duplicate, unmatched_gl (only in the GL) or unmatched_reporting
    (only in the reporting file). Returns the count for each label.

    Use this when the user asks to reconcile, compare or match the two files, or
    changes the tolerance. A difference counts as within tolerance if it is at most
    dollar_tolerance dollars OR at most percent_tolerance percent of the GL amount.
    Do NOT use this to answer policy questions; those are in the documents.
    """
    global latest_results

    for path in [gl_file, report_file]:
        if not os.path.exists(path):
            return f"Error: I could not find a file at '{path}'."
    if dollar_tolerance < 0 or percent_tolerance < 0:
        return "Error: tolerances cannot be negative."

    try:
        gl = load_and_clean(gl_file)
        report = load_and_clean(report_file)
    except Exception as error:
        return f"Error: {error}"

    # Find IDs that appear more than once in either file.
    gl_repeats = gl["Transaction_ID"][gl["Transaction_ID"].duplicated()]
    report_repeats = report["Transaction_ID"][report["Transaction_ID"].duplicated()]
    duplicate_ids = set(gl_repeats) | set(report_repeats)

    # Keep one copy of each ID so the merge lines up one row with one row.
    gl = gl.drop_duplicates(subset="Transaction_ID")
    report = report.drop_duplicates(subset="Transaction_ID")

    # Put the two files side by side, joined on Transaction ID.
    # how="outer" keeps rows that are only in one file.
    # indicator=True adds a "_merge" column saying where each row came from.
    merged = pd.merge(gl, report, on="Transaction_ID", how="outer",
                      suffixes=("_gl", "_rpt"), indicator=True)

    # Give every row a label, one row at a time.
    labels = []
    for i in range(len(merged)):
        row = merged.iloc[i]
        difference = abs(row["Amount_rpt"] - row["Amount_gl"])
        allowed_by_percent = abs(row["Amount_gl"]) * percent_tolerance / 100

        if row["Transaction_ID"] in duplicate_ids:
            labels.append("duplicate")
        elif row["_merge"] == "left_only":
            labels.append("unmatched_gl")
        elif row["_merge"] == "right_only":
            labels.append("unmatched_reporting")
        elif difference > dollar_tolerance and difference > allowed_by_percent:
            labels.append("amount_mismatch")
        elif row["Date_gl"] != row["Date_rpt"]:
            labels.append("date_mismatch")
        elif difference < 0.005:  # less than half a cent: the same amount
            labels.append("exact_match")
        else:
            labels.append("within_tolerance")

    merged["Status"] = labels
    merged["Difference"] = (merged["Amount_rpt"] - merged["Amount_gl"]).round(2)
    merged = merged.drop(columns=["_merge"])

    latest_results = merged  # save for summarize_exceptions and export_exceptions

    counts = merged["Status"].value_counts()
    cleared = counts.get("exact_match", 0) + counts.get("within_tolerance", 0)

    result = f"Reconciled {len(merged)} unique transactions "
    result += f"(tolerance: ${dollar_tolerance} or {percent_tolerance}%).\n"
    for status, count in counts.items():
        result += f"- {status}: {count}\n"
    result += f"Cleared (exact or within tolerance): {cleared}. Exceptions needing review: {len(merged) - cleared}."
    return result


# ---------- Helper (not a tool): a likely reason for each exception ----------

def likely_reason(row) -> str:
    """Give a simple rule-based reason for one exception row."""
    status = row["Status"]

    if status == "duplicate":
        return "Duplicate: the same ID appears more than once (possible double upload)."
    if status == "unmatched_gl":
        return "Missing from reporting file: not sent yet, or filtered out by mistake."
    if status == "unmatched_reporting":
        return "Missing from GL: entered only in reporting, or belongs to another month."
    if status == "date_mismatch":
        days = abs((row["Date_rpt"] - row["Date_gl"]).days)
        return f"Timing difference: same amount, dates {days} day(s) apart."
    if status == "amount_mismatch":
        ratio = row["Amount_rpt"] / row["Amount_gl"]
        if round(ratio, 2) == 10:
            return "Keying error: reporting amount is 10x the GL amount (extra zero)."
        if round(ratio, 2) == 0.1:
            return "Keying error: reporting amount is 1/10 of the GL amount (missing digit)."
        return "Amount difference outside tolerance: check the original invoice."
    return ""


# ---------- Tool 3 ----------

@tool
def summarize_exceptions(top_n: int = 5) -> str:
    """
    Summarize the exceptions from the most recent reconciliation: the count and
    dollar total for each exception type, plus the top_n largest differences.

    Use this when the user asks how many exceptions there are, how much money is
    involved, or which items are the biggest. match_records must be run first.
    Do NOT use this before match_records has been run.
    """
    if latest_results is None:
        return "Error: no reconciliation has been run yet. Run match_records first."
    if top_n < 1:
        return "Error: top_n must be at least 1."

    exceptions = latest_results[~latest_results["Status"].isin(["exact_match", "within_tolerance"])]
    if len(exceptions) == 0:
        return "There are no exceptions. Every record matched."

    result = "Exceptions by type (count, dollars involved):\n"
    for status in exceptions["Status"].unique():
        group = exceptions[exceptions["Status"] == status]
        # For unmatched items there is no difference, so use the amount that does exist.
        dollars = group["Difference"].abs().sum()
        if status == "unmatched_gl":
            dollars = group["Amount_gl"].sum()
        if status == "unmatched_reporting":
            dollars = group["Amount_rpt"].sum()
        result += f"- {status}: {len(group)} items, ${dollars:,.2f}\n"

    # The largest differences between matched pairs.
    largest = exceptions.dropna(subset=["Difference"])
    largest = largest.reindex(largest["Difference"].abs().sort_values(ascending=False).index)
    result += f"\nTop {top_n} largest differences:\n"
    for i in range(min(top_n, len(largest))):
        row = largest.iloc[i]
        result += (f"- {row['Transaction_ID']}: GL ${row['Amount_gl']:,.2f} vs "
                   f"reporting ${row['Amount_rpt']:,.2f}, difference ${row['Difference']:,.2f} "
                   f"({row['Status']})\n")
    return result


# ---------- Tool 4 ----------

@tool
def export_exceptions(output_file: str = "exceptions_report.xlsx") -> str:
    """
    Write the most recent reconciliation to an Excel file with two tabs:
    'Summary' (counts and dollar totals per status) and 'Exceptions'
    (every exception with both records side by side and a likely reason).

    Use this when the user asks for a file, report, export or download.
    match_records must be run first. Do NOT use this just to answer a question.
    """
    if latest_results is None:
        return "Error: no reconciliation has been run yet. Run match_records first."
    if not output_file.endswith(".xlsx"):
        return "Error: the output file name must end in .xlsx."

    exceptions = latest_results[~latest_results["Status"].isin(["exact_match", "within_tolerance"])].copy()
    exceptions["Likely_Reason"] = exceptions.apply(likely_reason, axis=1)

    summary = latest_results.groupby("Status").agg(
        Count=("Transaction_ID", "count"),
        Total_Difference=("Difference", lambda d: d.abs().sum()),
    ).reset_index()

    try:
        with pd.ExcelWriter(output_file) as writer:
            summary.to_excel(writer, sheet_name="Summary", index=False)
            exceptions.to_excel(writer, sheet_name="Exceptions", index=False)
    except Exception as error:
        return f"Error: could not write the file ({error})."

    return f"Saved {len(exceptions)} exceptions to '{output_file}' (tabs: Summary, Exceptions)."


# ---------- Try the tools by running:  python tools.py ----------
# Because of @tool, each tool is now a LangChain tool object, so we call it with
# .invoke({...}) and pass the inputs as a dictionary (the same way the agent does).

if __name__ == "__main__":
    print(validate_and_clean.invoke({"file_path": "data/reporting_file.xlsx"}))
    print()
    print(match_records.invoke({"gl_file": "data/general_ledger.xlsx",
                                "report_file": "data/reporting_file.xlsx"}))
    print()
    print(summarize_exceptions.invoke({}))
    print(export_exceptions.invoke({"output_file": "data/exceptions_report.xlsx"}))
