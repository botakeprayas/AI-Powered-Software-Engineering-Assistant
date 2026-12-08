"""Ask questions. Every answer records the repository version it was based on."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from frontend.format import citation_rows, history_rows, version_text  # noqa: E402
from frontend.ui import call, get_client, pick_repo  # noqa: E402

POLICIES = {
    "server default": None,
    "update the index first, then answer": "update",
    "answer from the old version with a warning": "warn",
    "refuse while the index is stale": "block",
}

st.set_page_config(page_title="Chat", page_icon="💬", layout="wide")
st.title("Chat")
client = get_client()
repo = pick_repo(client)
info = call(client.info)
with st.sidebar:
    st.header("Answer settings")
    policy_label = st.selectbox("When the index is stale", list(POLICIES), key="chat_policy")
    judge = st.checkbox("Use the LLM judge (one extra model call)", value=True, key="chat_judge")
    reuse = st.checkbox("Reuse a stored answer if the content is identical", key="chat_reuse")
    mock = False
    if info["mock_allowed"]:
        mock = st.checkbox("Use the MOCK provider (canned text)", key="chat_mock")

question = st.text_area("Your question", key="chat_question", height=100)
if st.button("Ask", type="primary", key="chat_ask", disabled=len(question.strip()) < 3):
    with st.spinner("Checking the index, searching and answering (a local model can be slow)..."):
        resp = call(client.chat, repo["id"], question, POLICIES[policy_label], judge, reuse, mock)
    if resp["from_history"]:
        st.info(f"Stored answer #{resp['history_id']} reused: same content and settings.")
    st.markdown(resp["markdown"])
    level = resp["evidence_level"]
    st.caption(
        f"Based on {version_text(resp['version'])} · index was {resp['freshness']} · "
        f"history #{resp['history_id']}"
        + (f" · evidence level: {level} (rule-based, not a probability)" if level else "")
    )
    if resp["citations"]:
        st.dataframe(citation_rows(resp["citations"]), hide_index=True)
    for warning in resp["warnings"]:
        st.warning(warning)
    if resp["index_update"]:
        st.code(resp["index_update"], language=None)

st.subheader("Answer history")
history = call(client.answers, repo["id"], 50)
if not history:
    st.caption("No stored answers yet.")
    st.stop()
st.dataframe(history_rows(history), hide_index=True)
chosen = st.selectbox("Open a stored answer", [a["id"] for a in history], key="chat_open")
detail = call(client.answer, repo["id"], chosen)
if detail["outdated"]:
    st.warning(detail["outdated_reason"])
else:
    st.success("This answer is based on the content that is indexed now.")
st.caption(f"Question: {detail['question']} · based on {version_text(detail['version'])}")
st.markdown(detail["markdown"])
if detail["citations"]:
    st.dataframe(citation_rows(detail["citations"]), hide_index=True)