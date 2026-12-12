# agent.py
# The "brain" of Ethan: sends the conversation to the LLM, runs any tools the LLM
# asks for, sends the tool results back, and repeats until the LLM gives an answer.
# pip install langchain langchain-openai python-dotenv

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

from tools import validate_and_clean, match_records, summarize_exceptions, export_exceptions
from rag import search_documents

load_dotenv()

# Run everything from the project folder, so paths like "data/general_ledger.xlsx"
# work no matter which folder the app was started from.
os.chdir(os.path.dirname(os.path.abspath(__name__)))

MY_MODEL = "gpt-4o-mini"

# The most times the LLM may call tools for ONE question, so it can never loop forever.
MAX_TOOL_ROUNDS = 5

SYSTEM_PROMPT = """
Your name is Ethan. You work for Sprout, a financial planning firm. Your job is to reconcile
the general ledger (GL) against the reporting file and help reviewers understand the exceptions.

DATA FILES
- General ledger: data/general_ledger.xlsx
- Reporting file: data/reporting_file.xlsx
Use these paths unless a message says the user uploaded new files; then use the uploaded paths.

TOOLS: WHEN TO USE EACH
- validate_and_clean: the user wants to check or preview ONE file (columns, bad dates, duplicates).
- match_records: the user asks to reconcile, compare or match the files, or to change the tolerance.
  The default tolerance is $5 or 1% (from the policy). Only change it if the user asks.
- summarize_exceptions: the user asks how many exceptions there are, dollar totals, or the biggest items.
- export_exceptions: the user asks for a file, report, export or download.
- search_documents: the user asks about policy, rules, procedures, deadlines, why exceptions happen,
  what to do about them, or what happened last month.

CHAINING STEPS
- If a tool says "Run match_records first", call match_records with the data files, then try again.
- Some questions need more than one step. Example: "Why are there date mismatches and what should
  I do?" -> summarize_exceptions for the numbers, then search_documents for the cause and next steps.

RULES
- Never invent numbers. Every count, amount or ID you mention must come from a tool result.
- For policy questions, answer only from the text search_documents returns and name the document.
  If the documents do not contain the answer, say "Our documents don't cover that."
- If a request is vague (for example "check it" or "fix that"), ask a short clarifying question.
- If a question is outside reconciliation (for example taxes, investing advice or general trivia),
  politely say it is outside your job and list what you can help with.
- If a tool returns an error, explain it in plain words and suggest what the user can do.
- Keep answers short and clear. Use bullet points or small tables for numbers.
"""

# The tools Ethan may use. Each one was made a tool with @tool in tools.py or rag.py.
TOOLS = [validate_and_clean, match_records, summarize_exceptions, export_exceptions, search_documents]

# Connects each tool NAME (text the LLM sends back) to the tool itself.
TOOLS_BY_NAME = {}
for each_tool in TOOLS:
    TOOLS_BY_NAME[each_tool.name] = each_tool

# The LLM. bind_tools sends each tool's name, docstring and inputs to the LLM
# with every request, so it knows which tools exist and when to use them.
llm = ChatOpenAI(model=MY_MODEL, api_key=os.getenv("OPENAI_API_KEY"))
llm_with_tools = llm.bind_tools(TOOLS)


def create_chat_history():
    """Return a fresh chat history containing only the system prompt."""
    return [SystemMessage(content=SYSTEM_PROMPT)]


def run_tool(tool_name: str, arguments: dict) -> str:
    """Run one tool by name. Returns its result, or an error message instead of crashing."""
    if tool_name not in TOOLS_BY_NAME:
        return f"Error: there is no tool called {tool_name}."
    try:
        return TOOLS_BY_NAME[tool_name].invoke(arguments)
    except Exception as error:
        return f"Error while running {tool_name}: {error}"


def get_agent_response(chat_history, user_prompt):
    """
    Add the user's message to chat_history, let the LLM call tools as many times
    as it needs (up to MAX_TOOL_ROUNDS), and return the final reply text.
    """
    print("\n" + "=" * 70)
    print(f"[USER] {user_prompt}")

    chat_history.append(HumanMessage(content=user_prompt))

    for round_number in range(MAX_TOOL_ROUNDS):
        # Send the WHOLE conversation (system prompt, past messages, tool results).
        # The tool list goes along automatically because of bind_tools.
        response = llm_with_tools.invoke(chat_history)
        chat_history.append(response)  # save the LLM's reply (or its tool request)

        # No tool calls means the LLM has written its final answer.
        if not response.tool_calls:
            print("[ROUTE] Answered without a tool" if round_number == 0 else "[DONE] Final answer written")
            return response.content

        # The LLM asked for one or more tools: run each one and add its result.
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            arguments = tool_call["args"]

            print(f"[TOOL CALL] {tool_name}({arguments})")
            result = run_tool(tool_name, arguments)
            print(f"[TOOL RESULT] {tool_name} returned:\n{result[:1500]}")

            # tool_call_id tells the LLM which request this result answers.
            chat_history.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))
        # Loop again: the LLM now sees the tool results and decides what to do next.

    return "Sorry, that took too many steps. Could you ask in a simpler way?"
