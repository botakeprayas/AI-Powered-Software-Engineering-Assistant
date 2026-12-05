"""Assemble the Phase 9 report from analysis.json.

No number is typed by hand and every verdict is generated from the data. 'improvement' and
'regression' appear only when a 95% paired bootstrap interval excludes 0. Regressions and every
item where B4 did worse than B2 have their own section. The novelty claim stays NOT MADE until
the author supplies one.
"""

from __future__ import annotations

import json
from pathlib import Path

from core.experiments.analysis import PRIMARY
from core.experiments.charts import cost_bars, difference_plot, metric_bars, save_figure
from core.experiments.errors import (
    analyze_errors,
    determinism_summary,
    tag_counts,
    write_cases_csv,
)
from core.experiments.rundata import load_run
from core.experiments.systems import SYSTEMS
from core.experiments.tables import (
    GROUP_METRICS,
    GROUP_ORDER,
    GROUP_TITLES,
    audit_rows,
    comparison_rows,
    cost_rows,
    md_table,
    outcome_counts,
    resource_rows,
    summary_rows,
    testexec_rows,
    verdict,
    write_table,
)

RELATED_INTRO = (
    "Title-level starting list from six searches. **None of these was read in full for this "
    "report. Read each one before citing it.**"
)
RELATED_WORKS = (
    ("RepoCoder (iterative retrieval and generation, repository-level completion)",
     "retrieval-augmented repository code generation, a different task"),
    ("GraphCodeBERT (code representations with data flow)",
     "structure-aware code representations"),
    ("SWE-bench (resolving real GitHub issues)", "the standard patch-level benchmark"),
    ("GraphCoder, CodeRAG, RANGER",
     "graph-based retrieval for repository generation: graph expansion alone is not new"),
    ("SWE-QA (repository-level code question answering)",
     "the closest benchmark for the question-answering half"),
    ("Musco et al. (call-graph impact prediction, mutation testing)",
     "ground truth from executed changes; precision next to recall"),
    ("Ripple (intent-aware impact analysis with LLMs, ICSE 2026)",
     "an LLM-based competitor for the impact half"),
    ("Dataset and preliminary study of GPT-5 for code-change impact analysis",
     "exact-match scoring of LLM impact predictions"),
)
RELATED_STARTER = (
    RELATED_INTRO + "\n\n" + md_table(["Work", "Why it matters here"], RELATED_WORKS) + "\n"
)

LIMITATIONS = (
    "Results hold for these repositories, this benchmark, one local model and one machine.",
    "The benchmark was labeled by the developer of the tool, which can bias question wording "
    "and gold choices toward what the tool handles.",
    "Gold locations are symbol-sized line ranges, and retrieval is scored by line overlap only.",
    "Automatic answer correctness is a location-based proxy (a claim citing the right code), "
    "not proof that the claim is right. Human grades decide where they exist.",
    "Rule-based validation is part of B4 and is also the instrument that scores unsupported "
    "claims, so B4's final unsupported rate is low by construction. The blinded human audit is "
    "the honest measure.",
    "B4 combines two changes (graph expansion and validation filtering), so a gain cannot be "
    "attributed to one of them without the B4a and B4b ablations.",
    "All systems share one equal evidence budget. A different budget can change the ranking.",
    "Thresholds and prompts were tuned on dev items only. Tuning after seeing the test split "
    "would invalidate its held-out status.",
    "Memorization of public repositories by the model cannot be ruled out.",
    "Python CPU time excludes the model server. Tokens and Ollama's own timings are the primary "
    "cost numbers. GPU time is not measured, only whole-GPU memory and utilization.",
    "Impact gold derived by reading is weaker than gold derived from executed changes.",
    "Static analysis cannot see dynamic calls, so a missing dependency is not proof of safety.",
    "Intervals are percentile bootstrap intervals over items. Only the four primary comparisons "
    "are confirmatory. Everything else is exploratory and not corrected for multiple testing.",
)
CASE_HEADER = [
    "item", "category", "outcome", "metric", "first", "second", "tags (hints)", "question",
]


def development_reasons(analysis: dict) -> list[str]:
    run = analysis["run"]
    splits = {r["split"] for r in analysis["per_item"]}
    reasons = []
    if run.get("mock"):
        reasons.append("the run used the MOCK provider (canned text, not a model)")
    if not run.get("labels_verified"):
        reasons.append("some gold labels are not verified or were not labeled blind")
    if "test" not in splits:
        reasons.append("it has no test-split items, so nothing is held out")
    if "dev" in splits and "test" in splits:
        reasons.append("dev and test items are mixed in one analysis")
    return reasons


def primary_lines(analysis: dict, first: str = "B4", second: str = "B2") -> list[str]:
    found = {(c["metric"], c["group"]): c for c in analysis["comparisons"] if c["primary"]}
    lines = []
    for metric, group in PRIMARY:
        label = f"{first} vs {second} on {metric} ({GROUP_TITLES.get(group, group)})"
        comp = found.get((metric, group))
        if comp is None:
            lines.append(f"- {label}: **not computed** (no data for this metric or group).")
            continue
        better_label, better, worse_label, worse, tied = outcome_counts(comp)
        lines.append(
            f"- {label}: **{verdict(comp)}**; mean difference {comp['mean_difference']:+.3f} "
            f"over {comp['n']} item(s); {better_label} {better}, {worse_label} {worse}, "
            f"tied {tied}."
        )
    return lines


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def case_rows(cases: list[dict], outcomes: tuple[str, ...]) -> list[list]:
    return [
        [c["item"], c["category"], c["outcome"], c["metric"], fmt(c["first_value"]),
         fmt(c["second_value"]), "; ".join(c["tags"]) or "-", c["question"][:80]]
        for c in cases if c["outcome"] in outcomes
    ]


def block(out: Path, name: str, header: list, rows: list[list], empty: str) -> str:
    return write_table(out / "tables", name, header, rows) if rows else empty


def determinism_lines(analysis: dict) -> list[str]:
    found = determinism_summary(analysis)
    if not found["measured"]:
        return ["Nondeterminism was **not measured** (single repeat). Run with `--repeats 3`."]
    lines = [f"Seed {found['seed']}; Ollama {found['ollama']}."]
    for system, entry in found["systems"].items():
        text = (
            f"- {system}: {entry['stable']} of {entry['items_repeated']} "
            "repeated item(s) stable"
        )
        if entry["unstable"]:
            text += f"; unstable: {', '.join(entry['unstable'])}"
        lines.append(text)
    return lines


def novelty_lines(text: str) -> list[str]:
    if text.strip():
        return [text.strip()]
    return [
        "Novelty claim: **NOT MADE**.",
        "",
        "TODO(author): before claiming anything is new, do a documented literature search "
        "(arXiv, ACL Anthology, ICSE/FSE/ASE/ISSTA, 2023 to 2026, with the search strings and "
        "dates in the related-work log) and state the exact difference in method or evaluation. "
        "If a paper already runs this comparison, say so.",
    ]


def build_report(
    analysis: dict, cases: list[dict], figures: list[str], out: Path,
    first: str = "B4", second: str = "B2", novelty_text: str = "",
) -> str:
    run = analysis["run"]
    reasons = development_reasons(analysis)
    out_lines = ["# Phase 9: hybrid retrieval, graph expansion and validation vs semantic RAG", ""]
    if reasons:
        out_lines += ["> **DEVELOPMENT REPORT. Do not quote these numbers as results.** Because:"]
        out_lines += [f"> - {reason}" for reason in reasons] + [""]
    for warning in analysis["warnings"]:
        out_lines.append(f"- WARNING: {warning}")
    out_lines += [
        "", "## 1. Question and design", "",
        "Does combining hybrid retrieval, dependency-graph expansion and source-grounded answer "
        "validation improve cross-file answer accuracy and change-impact recall compared with "
        "semantic RAG alone?", "",
    ]
    descriptions = [
        [s, SYSTEMS[s].description if s in SYSTEMS else "?"] for s in run["systems"]
    ]
    out_lines += [md_table(["system", "description"], descriptions), ""]
    rules = [[k, v] for k, v in (run.get("rules") or {}).items()]
    out_lines += ["Rules identical for every system:", "", md_table(["rule", "value"], rules), ""]
    out_lines += ["## 2. Reproducibility", ""]
    bench = run.get("benchmark") or {}
    env = run.get("environment") or {}
    facts = [
        ["run id", run.get("run_id")],
        ["fingerprint", run.get("fingerprint")],
        ["benchmark", bench.get("name")],
        ["benchmark file sha256", bench.get("file_sha256")],
        ["split digests", bench.get("digests")],
        ["repositories", run.get("repos")],
        ["model", run.get("llm")],
        ["ollama", run.get("ollama")],
        ["embedding model", run.get("embedding_model")],
        ["project commit", env.get("project_commit")],
        ["project tree dirty", env.get("project_dirty")],
        ["python", env.get("python")],
        ["platform", env.get("platform")],
        ["packages", env.get("packages")],
        ["bootstrap seed / resamples", f"{analysis['seed']} / {analysis['resamples']}"],
    ]
    out_lines += [md_table(["fact", "value"], facts), ""]
    out_lines += [
        "## 3. Primary comparisons (confirmatory)", "",
        "Fixed before any test run. A verdict of improvement or regression means the 95% paired "
        "bootstrap interval excludes 0.", "",
    ]
    out_lines += primary_lines(analysis, first, second) + [""]
    header, rows = comparison_rows(analysis, True)
    empty = "No primary comparison computed."
    out_lines += [block(out, "primary_comparisons", header, rows, empty), ""]
    out_lines += ["## 4. Results by question type", ""]
    for group in GROUP_ORDER:
        header, rows = summary_rows(analysis, group)
        if rows:
            out_lines += [
                f"### {GROUP_TITLES[group]}", "",
                block(out, f"summary_{group}", header, rows, ""), "",
            ]
    out_lines += ["## 5. Test execution against the gold patches", ""]
    header, rows = testexec_rows(analysis)
    out_lines += [block(out, "test_execution", header, rows, "Test execution was not run."), ""]
    out_lines += ["## 6. Blinded human audit of final claims", ""]
    header, rows = audit_rows(analysis)
    out_lines += [block(out, "claim_audit", header, rows, "No audit grades were provided."), ""]
    out_lines += [f"## 7. Regressions: where {first} was worse than {second}", ""]
    regressions = [c for c in analysis["comparisons"] if verdict(c) == "regression"]
    if regressions:
        only = {"comparisons": [{**c, "primary": False} for c in regressions]}
        header, rows = comparison_rows(only, False)
        out_lines += [
            "Comparisons whose interval excludes 0 in the unfavorable direction:", "",
            block(out, "regressions", header, rows, ""), "",
        ]
    else:
        out_lines += [
            "No comparison shows a regression with an interval that excludes 0. "
            "Item-level losses below still matter.", "",
        ]
    losses = case_rows(cases, ("loss", "missing"))
    out_lines += [
        f"Every item where {first} scored below {second} on its primary metric "
        f"({len(losses)}), with heuristic diagnosis tags:", "",
        block(out, "item_losses", CASE_HEADER, losses, "No item-level losses."), "",
    ]
    counts = tag_counts(cases)
    if counts:
        listed = ", ".join(f"{k}={v}" for k, v in counts.items())
        out_lines += [f"Tag counts for the losses: {listed}", ""]
    sampled = case_rows(cases, ("win", "tie_both_fail", "tie_both_ok"))
    out_lines += [
        "A seeded sample of wins and ties:", "",
        block(out, "item_samples", CASE_HEADER, sampled, "none"), "",
    ]
    out_lines += ["## 8. Exploratory comparisons (not corrected for multiple testing)", ""]
    header, rows = comparison_rows(analysis, False)
    out_lines += [block(out, "exploratory_comparisons", header, rows, "none"), ""]
    out_lines += ["## 9. Latency and local compute cost", ""]
    header, rows = cost_rows(analysis)
    out_lines += [md_table(header, rows), ""]
    header, rows = resource_rows(analysis)
    empty = "No sampled resource pass was run."
    out_lines += [block(out, "resources", header, rows, empty), ""]
    out_lines += ["## 10. Determinism", ""] + determinism_lines(analysis) + [""]
    if figures:
        out_lines += ["## 11. Figures", ""] + [f"![{Path(f).stem}]({f})" for f in figures] + [""]
    out_lines += ["## 12. Limitations", ""] + [f"- {item}" for item in LIMITATIONS] + [""]
    out_lines += ["## 13. Related work and novelty", "", RELATED_STARTER, ""]
    out_lines += novelty_lines(novelty_text)
    return "\n".join(out_lines) + "\n"


def make_figures(analysis: dict, out: Path) -> list[str]:
    folder = out / "figures"
    saved: list[str] = []
    jobs = [
        (f"bars_{g}.png", metric_bars(analysis, g, GROUP_METRICS[g], GROUP_TITLES[g]))
        for g in GROUP_ORDER
    ]
    jobs += [("differences.png", difference_plot(analysis)), ("cost.png", cost_bars(analysis))]
    for name, fig in jobs:
        if fig is not None:
            save_figure(fig, folder / name)
            saved.append(f"figures/{name}")
    return saved


def write_report(
    run_dir: str | Path, analysis_path: str | Path | None = None,
    out_dir: str | Path | None = None, first: str = "B4", second: str = "B2",
    seed: int = 0, novelty_text: str = "",
) -> dict:
    run_dir = Path(run_dir)
    path = Path(analysis_path) if analysis_path else run_dir / "analysis.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} was not found; run exp_analyze.py metrics first")
    analysis = json.loads(path.read_text(encoding="utf-8"))
    run = load_run(run_dir)
    if analysis["run"].get("fingerprint") != run.header.get("fingerprint"):
        raise ValueError("analysis.json does not belong to this run (fingerprints differ)")
    out = Path(out_dir) if out_dir else run_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    cases = analyze_errors(run, analysis["per_item"], first, second, seed)
    cases_path = write_cases_csv(cases, out / "error_analysis.csv")
    figures = make_figures(analysis, out)
    text = build_report(analysis, cases, figures, out, first, second, novelty_text)
    report_path = out / "report.md"
    report_path.write_text(text, encoding="utf-8")
    return {
        "report": report_path, "cases": cases_path, "figures": figures,
        "development": bool(development_reasons(analysis)),
    }