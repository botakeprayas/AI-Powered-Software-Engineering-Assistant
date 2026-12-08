"""Home: API status, index a folder, list repositories, check freshness."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from frontend.client import ApiClientError  # noqa: E402
from frontend.format import freshness_kind, ingest_lines, repo_rows  # noqa: E402
from frontend.ui import call, get_client, show_error  # noqa: E402

st.set_page_config(page_title="Assistant", page_icon="🧭", layout="wide")
st.title("AI Software Engineering Assistant")
st.caption("This frontend only calls the HTTP API. No engine code runs in this process.")

client = get_client()
try:
    client.health()
except ApiClientError as exc:
    show_error(exc)
    st.info("Start the API first: uvicorn api.main:create --factory --host 127.0.0.1 --port 8000")
    st.stop()

info = call(client.info)
ready = call(client.ready)
cols = st.columns(4)
cols[0].metric("API version", info["api_version"])
cols[1].metric("Status", ready["status"])
cols[2].metric("Key required", "yes" if info["auth_required"] else "no")
cols[3].metric("Model", f"{info['llm_provider']}/{info['llm_model']}")
st.caption(
    f"Embedding model: {info['embedding_model']} "
    f"({'loaded' if info['embedding_loaded'] else 'loads on first use'}). "
    "The API can only read folders under: " + ", ".join(info["allowed_roots"])
)

st.subheader("Index a repository")
roots = info["allowed_roots"]
path = st.text_input("Folder path", value=roots[0] if roots else "", key="ingest_path")
force = st.checkbox("Recompute the whole graph (slower)", key="ingest_force")
if st.button("Index repository", type="primary", key="ingest_go"):
    with st.spinner("Indexing (the first run can take minutes)..."):
        result = call(client.ingest, path, force)
    st.session_state["repo_id"] = result["repo"]["id"]
    st.success("Indexed.")
    st.code("\n".join(ingest_lines(result)), language=None)

st.subheader("Repositories")
repos = call(client.list_repos)
if not repos:
    st.info("No repository is registered yet.")
    st.stop()
st.dataframe(repo_rows(repos), hide_index=True)
ids = [r["id"] for r in repos]
chosen = st.selectbox("Repository", ids, key="home_repo")
left, right = st.columns(2)
if left.button("Check freshness", key="home_fresh"):
    fresh = call(client.freshness, chosen)
    getattr(st, freshness_kind(fresh["status"]))(f"{fresh['status'].upper()}: {fresh['headline']}")
    for reason in fresh["reasons"]:
        st.caption(reason)
confirm = right.checkbox("Yes, remove it from the list (files stay on disk)", key="home_confirm")
if right.button("Remove from list", key="home_remove", disabled=not confirm):
    call(client.delete_repo, chosen)
    st.rerun()