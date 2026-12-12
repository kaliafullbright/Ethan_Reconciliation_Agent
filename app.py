# pip install streamlit
# run with: streamlit run app.py

import os
import streamlit as st

from langchain_core.messages import SystemMessage

import tools
from agent import create_chat_history, get_agent_response

# Avatars: use emojis, or swap in image paths/URLs (e.g. "assets/ethan.png")
USER_AVATAR = "🧑‍💼"
ETHAN_AVATAR = "🌷"

AVATARS = {
    "user": USER_AVATAR,
    "assistant": ETHAN_AVATAR,
}

company_logo = "images/Sprouting Logo.png"
scout_icon = "images/Sprout_icon.png"

st.set_page_config(page_title="Ethan - Reconciliation Agent",
                   page_icon=scout_icon if os.path.exists(scout_icon) else ETHAN_AVATAR)
if os.path.exists(company_logo):  # skip the logo instead of crashing if the file is missing
    st.image(company_logo)
st.title(f"{ETHAN_AVATAR} Ethan")
st.caption("Your Excel reconciliation assistant")

# Streamlit reruns this script on every interaction,
# so memory has to live in session_state.
if "chat_history" not in st.session_state:
    st.session_state.chat_history = create_chat_history()

# ---------- Sidebar: file uploads, download, reset ----------
with st.sidebar:
    st.header("Files")
    st.write("Ethan uses the sample files in the data folder unless you upload your own.")
    gl_upload = st.file_uploader("General ledger (.xlsx)", type="xlsx")
    report_upload = st.file_uploader("Reporting file (.xlsx)", type="xlsx")

    if st.button("Use uploaded files"):
        if gl_upload is None or report_upload is None:
            st.warning("Please upload both files first.")
        else:
            # Save the uploads to disk, because the tools read files by path.
            os.makedirs("uploads", exist_ok=True)
            with open("uploads/general_ledger.xlsx", "wb") as file:
                file.write(gl_upload.getbuffer())
            with open("uploads/reporting_file.xlsx", "wb") as file:
                file.write(report_upload.getbuffer())
            # Tell Ethan (not shown in the chat) to use the new files from now on.
            st.session_state.chat_history.append(SystemMessage(
                content="The user uploaded new files. From now on use "
                        "gl_file='uploads/general_ledger.xlsx' and "
                        "report_file='uploads/reporting_file.xlsx'."
            ))
            st.success("Uploaded. Ask Ethan to reconcile them.")

    # Offer the exceptions report once Ethan has created it.
    if os.path.exists("exceptions_report.xlsx"):
        with open("exceptions_report.xlsx", "rb") as file:
            st.download_button("Download exceptions report", file, file_name="exceptions_report.xlsx")

    if st.button("Clear conversation"):
        st.session_state.chat_history = create_chat_history()
        st.rerun()

# ---------- Exceptions table (appears after a reconciliation) ----------
if tools.latest_results is not None:
    with st.expander("Exceptions from the latest reconciliation"):
        exceptions = tools.latest_results[
            ~tools.latest_results["Status"].isin(["exact_match", "within_tolerance"])
        ]
        choice = st.selectbox("Filter by exception type", ["All"] + sorted(exceptions["Status"].unique()))
        if choice != "All":
            exceptions = exceptions[exceptions["Status"] == choice]
        st.dataframe(exceptions, hide_index=True)

# ---------- Chat ----------
# Show previous messages. LangChain labels them "system", "human", "ai" or "tool".
# Only show human messages and AI messages that have text (an AI message with no
# text is just a tool request), so only the real conversation shows.
for message in st.session_state.chat_history:
    if message.type == "human":
        role = "user"
    elif message.type == "ai" and message.content:
        role = "assistant"
    else:
        continue
    with st.chat_message(role, avatar=AVATARS[role]):
        st.markdown(message.content)

# Handle new input
if user_prompt := st.chat_input("Ask Ethan a question..."):
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar=ETHAN_AVATAR):
        with st.spinner("Thinking..."):
            reply = get_agent_response(st.session_state.chat_history, user_prompt)
        st.markdown(reply)

    st.rerun()  # redraw so the exceptions table and download button appear right away
