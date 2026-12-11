"""Evaluation (read-only): validate a benchmark, view runs and reports. Launching a run
stays on the command line, because it takes hours and locks the test split."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from frontend.format import (  # noqa: E402
    available_groups,
    available_metrics,
    comparison_rows,
    summary_table,
)
from frontend.ui import call, get_client  # noqa: E402

st.set_page_config(page_title="Evaluation", page_icon="📊", layout="wide")
st.title("Evaluation")
st.caption(
    "Read-only. Run experiments with scripts/exp_run.py; they are too long for a web request."
)
client = get_client()
tab_bench, tab_runs = st.tabs(["Benchmarks", "Runs"])

with tab_bench:
    names = call(client.benchmarks)
    if not names:
        st.info("No benchmark files were found in the benchmarks folder.")
    else:
        name = st.selectbox("Benchmark", names, key="eval_bench")
        mapping = st.text_area("Repositories, one per line as id=path", key="eval_repos", height=80)
        strict = st.checkbox("Strict (unverified labels are errors)", key="eval_strict")
        if st.button("Validate", key="eval_validate"):
            repos = dict(line.split("=", 1) for line in mapping.splitlines() if "=" in line)
            result = call(client.validate_benchmark, name, repos, strict)
            show = st.success if result["ok"] else st.error
            show(f"{result['errors']} error(s), {result['warnings']} warning(s)")
            if not result["repository_check_done"]:
                st.caption("The repository check was NOT done (no repositories were given).")
            for problem in result["problems"]:
                severity = problem["severity"].upper()
                st.write(f"**{severity}** {problem['where']}: {problem['message']}")
            if result["summary"]:
                st.json(result["summary"])
            if result["digests"]:
                digests = ", ".join(f"{k}={v}" for k, v in result["digests"].items())
                st.caption(f"Split digests: {digests}")

with tab_runs:
    runs = call(client.runs)
    if not runs:
        st.info("No experiment runs were found.")
        st.stop()
    st.dataframe(runs, hide_index=True)
    run_id = st.selectbox("Run", [r["run_id"] for r in runs], key="eval_run")
    chosen = next(r for r in runs if r["run_id"] == run_id)
    if chosen["mock"]:
        st.error("This is a MOCK run: canned text, not research results.")
    if not chosen["finished"]:
        st.warning("This run did not finish.")
    if not chosen["analyzed"]:
        st.info("Not analyzed yet. Run: python scripts\\exp_analyze.py metrics --run <folder>")
        st.stop()
    analysis = call(client.run, run_id)["analysis"]
    for warning in analysis["warnings"] or []:
        st.warning(warning)
    summary = analysis["summary"]
    group = st.selectbox("Group", available_groups(summary), key="eval_group")
    metrics = available_metrics(summary, group)
    picked = st.multiselect("Metrics", metrics, default=metrics[:6], key="eval_metrics")
    systems = analysis["run"]["systems"]
    st.dataframe(summary_table(summary, systems, group, picked), hide_index=True)
    st.subheader("Paired comparisons (first minus second)")
    comparisons = sorted(analysis["comparisons"] or [], key=lambda c: not c["primary"])
    st.dataframe(comparison_rows(comparisons), hide_index=True)
    if chosen["has_report"]:
        with st.expander("Full report"):
            st.markdown(call(client.report, run_id))