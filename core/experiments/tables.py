"""Tables for the Phase 9 report. Built only from analysis.json: nothing is typed by hand."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

LOWER_BETTER = frozenset({
    "false_abstain", "error", "internal_error", "forbidden_hit", "unsupported_claim_rate",
    "final_unsupported_claim_rate", "wall_seconds", "cpu_seconds", "llm_seconds",
    "prompt_tokens", "completion_tokens", "n_llm_calls",
})
NEUTRAL = frozenset({"answered", "stable", "gold_files_removed"})
HIGHER_PREFIXES = (
    "recall@", "mrr", "fact_coverage", "auto_correct", "gold_coverage", "citation_correctness",
    "abstain_correct", "human_", "test_exec_success", "root_cause_", "impact_files",
    "impact_tests",
)
GROUP_ORDER = ("multi_file", "single_file", "unanswerable", "debugging", "impact", "all")
GROUP_TITLES = {
    "multi_file": "Cross-file and dependency questions", "single_file": "Single-file questions",
    "unanswerable": "Unanswerable questions", "debugging": "Debugging questions",
    "impact": "Change-impact items", "all": "All items",
}
ANSWER_METRICS = (
    "fact_coverage", "human_correct", "recall@5", "mrr", "gold_coverage",
    "citation_correctness", "final_unsupported_claim_rate", "answered",
)
GROUP_METRICS = {
    "multi_file": ANSWER_METRICS, "single_file": ANSWER_METRICS,
    "unanswerable": ("abstain_correct", "false_abstain", "answered"),
    "debugging": ("fact_coverage", "root_cause_cited", "human_correct", "test_exec_success"),
    "impact": (
        "impact_files_r@5", "impact_files_p@5", "impact_files_f1@5", "impact_files_r@all",
        "impact_files_known_r", "impact_tests_file_r@5",
    ),
    "all": (
        "false_abstain", "error", "unsupported_claim_rate", "final_unsupported_claim_rate",
        "answered",
    ),
}
COMPARISON_HEADER = [
    "comparison", "metric", "group", "items", "first", "second",
    "difference [95% interval]", "per item", "reading",
]
COST_METRICS = (
    ("wall_seconds", 2), ("llm_seconds", 2), ("prompt_tokens", 0),
    ("completion_tokens", 0), ("n_llm_calls", 1),
)


def direction(metric: str) -> int:
    """+1 when higher is better, -1 when lower is better, 0 when no direction is judged."""
    if metric in LOWER_BETTER:
        return -1
    if metric in NEUTRAL:
        return 0
    return 1 if metric.startswith(HIGHER_PREFIXES) else 0


def verdict(comp: dict) -> str:
    """A mechanical reading of one paired comparison (first minus second)."""
    if comp["n"] < 2 or comp.get("low") is None:
        return "too few items"
    if not comp["excludes_zero"]:
        return "no clear difference"
    sign = direction(comp["metric"])
    if sign == 0:
        return "difference (direction not judged)"
    return "improvement" if (comp["mean_difference"] > 0) == (sign > 0) else "regression"


def outcome_counts(comp: dict) -> tuple[str, int, str, int, int]:
    """(label, count, label, count, ties) in 'better / worse' terms where a direction exists."""
    wins, losses, ties = len(comp["wins"]), len(comp["losses"]), comp["ties"]
    sign = direction(comp["metric"])
    if sign > 0:
        return "better", wins, "worse", losses, ties
    if sign < 0:
        return "better", losses, "worse", wins, ties
    return "higher", wins, "lower", losses, ties


def fmt_entry(entry: dict | None, digits: int = 2) -> str:
    if not entry:
        return "-"
    text = f"{entry['mean']:.{digits}f}"
    if entry.get("low") is not None:
        text += f" [{entry['low']:.{digits}f}-{entry['high']:.{digits}f}]"
    return f"{text} (n={entry['n']})"


def md_table(header: Sequence, rows: Sequence[Sequence]) -> str:
    def cell(value) -> str:
        return "-" if value is None else str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(cell(h) for h in header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def write_table(out_dir: str | Path, name: str, header: Sequence, rows: Sequence[Sequence]) -> str:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = md_table(header, rows)
    (out / f"{name}.md").write_text(text + "\n", encoding="utf-8")
    with open(out / f"{name}.csv", "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows([["" if c is None else c for c in row] for row in rows])
    return text


def summary_rows(analysis: dict, group: str) -> tuple[list[str], list[list]]:
    systems = analysis["run"]["systems"]
    summary = analysis["summary"]
    metrics = [
        m for m in GROUP_METRICS[group]
        if any(m in summary.get(s, {}).get(group, {}) for s in systems)
    ]
    rows = [
        [s, *[fmt_entry(summary.get(s, {}).get(group, {}).get(m)) for m in metrics]]
        for s in systems if group in summary.get(s, {})
    ]
    return ["system", *metrics], rows


def comparison_rows(analysis: dict, primary: bool) -> tuple[list[str], list[list]]:
    rows = []
    for c in analysis["comparisons"]:
        if bool(c["primary"]) != primary:
            continue
        better_label, better, worse_label, worse, ties = outcome_counts(c)
        diff = f"{c['mean_difference']:+.3f}"
        if c["low"] is not None:
            diff += f" [{c['low']:+.3f} to {c['high']:+.3f}]"
        counts = f"{better_label} {better} / {worse_label} {worse} / tied {ties}"
        rows.append([
            f"{c['first']} vs {c['second']}", c["metric"], c["group"], c["n"],
            f"{c['mean_first']:.3f}", f"{c['mean_second']:.3f}", diff, counts, verdict(c),
        ])
    return COMPARISON_HEADER, rows


def cost_rows(analysis: dict) -> tuple[list[str], list[list]]:
    header = ["system", *[f"{m} (median / p90)" for m, _ in COST_METRICS]]
    rows = []
    for system in analysis["run"]["systems"]:
        data = analysis["cost"].get(system, {}).get("all", {})
        cells = []
        for metric, digits in COST_METRICS:
            d = data.get(metric)
            if not d:
                cells.append(None)
                continue
            median = f"{d['median']:.{digits}f}"
            p90 = f"{d['p90']:.{digits}f}"
            cells.append(f"{median} / {p90} (n={d['n']})")
        rows.append([system, *cells])
    return header, rows


def resource_rows(analysis: dict) -> tuple[list[str], list[list]]:
    header = [
        "system", "sampled calls", "peak Python RSS MB", "peak Ollama RSS MB",
        "peak GPU memory MiB", "max GPU utilization %",
    ]
    rows = [
        [s, e.get("calls"), e.get("peak_python_rss_mb"), e.get("peak_ollama_rss_mb"),
         e.get("peak_gpu_mem_mib"), e.get("max_gpu_util_pct")]
        for s, e in sorted(analysis.get("resources", {}).items())
    ]
    return header, rows


def testexec_rows(analysis: dict) -> tuple[list[str], list[list]]:
    summary = (analysis.get("testexec") or {}).get("summary", {})
    rows = [
        [s, e["attempted"], e["success"], f"{e['rate']:.2f}", e["verdicts"]]
        for s, e in sorted(summary.items())
    ]
    return ["system", "debugging items", "succeeded", "rate", "verdicts"], rows


def audit_rows(analysis: dict) -> tuple[list[str], list[list]]:
    rows = []
    for system, e in sorted((analysis.get("audit") or {}).items()):
        rate = e.get("not_supported_rate")
        text = None if not rate else f"{rate['rate']:.2f} [{rate['low']:.2f}-{rate['high']:.2f}]"
        rows.append([system, e["sampled"], e["judged"], e["unclear"], text])
    header = ["system", "claims sampled", "judged", "unclear", "not supported rate [Wilson]"]
    return header, rows