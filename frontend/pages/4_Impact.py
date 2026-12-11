"""Change-impact analysis for a pasted diff. Ranks are heuristic, not probabilities."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from frontend.ui import call, get_client, pick_repo  # noqa: E402

st.set_page_config(page_title="Impact", page_icon="🌊", layout="wide")
st.title("Change impact")
st.caption("Paste the output of `git diff`, run from the repository root.")
client = get_client()
repo = pick_repo(client)


def table(rows: list[dict]) -> None:
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.caption("none")


diff = st.text_area("Pasted diff", key="impact_diff", height=240)
left, middle, right, last = st.columns(4)
base = left.selectbox("The indexed folder is", ["auto", "old", "new"], key="impact_base")
use_git = middle.checkbox("Use Git history", value=True, key="impact_git")
use_ruff = right.checkbox("Run Ruff", value=True, key="impact_ruff")
depth = last.slider("Trace depth", 1, 5, 4, key="impact_depth")
if st.button("Analyze impact", type="primary", key="impact_go", disabled=not diff.strip()):
    with st.spinner("Mapping the diff and tracing the graph..."):
        report = call(client.impact, repo["id"], diff, base, use_git, use_ruff, depth)
    st.warning(report["disclaimer"])
    for note in report["notes"]:
        st.caption(f"Note: {note}")
    if report["units"]:
        st.subheader("Changed code, ranked")
        st.dataframe([u["summary"] for u in report["units"]], hide_index=True)
        for unit in report["units"]:
            s = unit["summary"]
            rank = s["heuristic rank (0-100)"]
            title = f"{s['rank']}. {s['changed code']} · {s['band']} (heuristic rank {rank})"
            with st.expander(title):
                st.caption(unit["what_changed"])
                table(unit["factors"])
                for note in unit["notes"]:
                    st.caption(f"Note: {note}")
                st.markdown("**Known dependents (confirmed edges)**")
                table(unit["known"])
                st.markdown("**Inferred dependents (NOT confirmed)**")
                table(unit["inferred"])
    st.subheader("Known dependencies (confirmed edges)")
    table(report["affected_known"])
    st.subheader("Inferred impacts (not confirmed)")
    table(report["affected_inferred"])
    st.subheader("Recommended tests")
    table(report["tests"])
    if report["test_command"]:
        st.code(report["test_command"], language="powershell")
    if report["skipped"]:
        st.subheader("Not analyzed")
        table(report["skipped"])
    with st.expander("What this analysis cannot see"):
        for line in report["limitations"]:
            st.markdown(f"- {line}")