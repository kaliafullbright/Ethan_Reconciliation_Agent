"""
Step 2 of RAG: Load the saved FAISS index → Search it for a question

agent.py imports search_documents from this file and gives it to the LLM as a tool.
Build the index first with:  python rag_step_1_build_index.py
"""
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.tools import tool

load_dotenv()

# --- Config ---
# Find faiss_index next to THIS file, so it works no matter which folder the app
# is started from. (The PyCharm Python console has no __file__, so there we fall
# back to the current folder.)
try:
    BASE_FOLDER = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_FOLDER = os.getcwd()

FAISS_INDEX_PATH = os.path.join(BASE_FOLDER, "faiss_index")
EMBEDDING_MODEL = "text-embedding-3-small"  # must match rag_step_1_build_index.py
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
TOP_K = 4  # how many chunks to return for each question (see the walkthrough for why 4)

# The index is loaded the first time someone searches, then kept here
# so we don't reload it for every question.
vectorstore = None


def load_index():
    """Load the FAISS index that rag_step_1_build_index.py saved."""
    global vectorstore
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, openai_api_key=OPENAI_API_KEY)
    # allow_dangerous_deserialization=True is required by LangChain to open a saved
    # index. It is safe here because we built this index ourselves.
    vectorstore = FAISS.load_local(FAISS_INDEX_PATH, embeddings,
                                   allow_dangerous_deserialization=True)
    print(f"[RAG] Loaded FAISS index from {FAISS_INDEX_PATH}")


@tool
def search_documents(question: str) -> str:
    """
    Search Sprout's reconciliation documents and return the most relevant passages.
    The documents are: the reconciliation policy (tolerance rule, matching rules,
    review priority, deadlines, sign-off), the guide to common exception causes
    (timing differences, duplicates, FX rounding, keying errors, missing items),
    and last month's (October 2026) reconciliation notes.

    Use this for questions about policy, rules, procedures, why exceptions happen,
    what to do about them, or what happened last month.
    Do NOT use this to count, match or total records in the Excel files; use the
    reconciliation tools for that.
    """
    if not question or not question.strip():
        return "Error: the search question was empty."

    if not os.path.exists(FAISS_INDEX_PATH):
        return f"Error: no document index at {FAISS_INDEX_PATH}. Run rag_step_1_build_index.py first."

    try:
        if vectorstore is None:
            load_index()
        # Returns the TOP_K closest chunks, each with a distance score.
        # FAISS gives a distance: LOWER means closer in meaning.
        results = vectorstore.similarity_search_with_score(question, k=TOP_K)
    except Exception as error:
        return f"Error: the document search is not working right now ({error})."

    # Print what was retrieved, so we can see it in the terminal.
    print(f"[RAG] Question: {question}")
    answer_text = ""
    for i, (chunk, score) in enumerate(results):
        source = os.path.basename(chunk.metadata["source"])
        print(f"[RAG] Chunk {i+1}: {source}, page {chunk.metadata['page'] + 1} (distance {score:.3f})")
        print("      " + chunk.page_content[:150].replace("\n", " ") + "...")
        answer_text += f"--- From {source} ---\n{chunk.page_content}\n\n"

    return answer_text


# Try it on its own by running:  python rag.py
if __name__ == "__main__":
    print(search_documents.invoke({"question": "What is our tolerance rule for amounts?"}))
