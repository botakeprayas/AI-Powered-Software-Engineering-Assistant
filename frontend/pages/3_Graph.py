"""Browse the dependency graph. Confirmed and uncertain relationships are shown apart."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from frontend.format import dependent_rows, relation_rows  # noqa: E402
from frontend.ui import call, get_client, pick_repo  # noqa: E402

st.set_page_config(page_title="Graph", page_icon="🕸️", layout="wide")
st.title("Dependency graph")
client = get_client()
repo = pick_repo(client)


def table(rows: list[dict], empty: str = "none") -> None:
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.caption(empty)


summary = call(client.graph_summary, repo["id"])
st.caption(
    f"{summary['files_analyzed']} file(s) analyzed, {summary['files_skipped']} skipped. "
    f"Nodes: {summary['nodes']}. Edges: {summary['edges']}."
)
query = st.text_input("Find a symbol (part of a name or file)", key="graph_q")
found = call(client.symbols, repo["id"], query, 50)
if not found["symbols"]:
    st.info("No matching symbols.")
    st.stop()
if found["truncated"]:
    st.caption(f"Showing 50 of {found['total']} matches. Type more to narrow it down.")
by_key = {s["key"]: s for s in found["symbols"]}


def symbol_label(key: str) -> str:
    symbol = by_key[key]
    return f"{symbol['qualname']}  ({symbol['file']}:{symbol['start_line']})"


key = st.selectbox("Symbol", list(by_key), key="graph_symbol", format_func=symbol_label)
depth = st.slider("Trace depth", 1, 5, 4, key="graph_depth")

near = call(client.neighbors, repo["id"], key)
st.subheader("Direct callers")
table(relation_rows(near["callers"]))
st.subheader("Direct callees")
table(relation_rows(near["callees"]))
st.subheader("Possible callers (uncertain, NOT confirmed)")
table(relation_rows(near["possible_callers"]))
st.caption(near["note"])

far = call(client.dependents, repo["id"], key, depth)
st.subheader("Known dependents (every link confirmed)")
table(dependent_rows(far["known"]))
st.subheader("Inferred dependents (at least one uncertain link)")
table(dependent_rows(far["inferred"]))
st.subheader("Tests that reach it")
table(dependent_rows(far["known_tests"] + far["inferred_tests"]))
for note in far["notes"]:
    st.caption(note)