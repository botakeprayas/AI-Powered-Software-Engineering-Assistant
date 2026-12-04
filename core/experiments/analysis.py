"""Compute every Phase 9 metric from a run folder (nothing here calls a model).

The output is one JSON-friendly dictionary: warnings first, then per-item rows, summaries with
bootstrap intervals, paired comparisons (with wins AND losses), latency and compute cost,
test execution and human-grading results when you provide them. Only the four comparisons
marked primary are confirmatory; everything else is exploratory.
"""

from __future__ import annotations

import csv
import json
import zlib
from collections import defaultdict
from pathlib import Path

from core.experiments.benchmark import CATEGORIES, CROSS_FILE, DEBUGGING, DEPENDENCY, IMPACT
from core.experiments.grading import audit_summary
from core.experiments.metrics import CLAIM_COUNTS, answer_scores, impact_scores
from core.experiments.rundata import RunData, load_run
from core.experiments.stats import bootstrap_mean, bootstrap_ratio, describe, paired_comparison
from core.experiments.testexec import load_testexec

ANALYSIS_VERSION = 1
DEFAULT_SEED = 1234
THIN_GROUP = 10
META_KEYS = frozenset({"item", "system", "category", "split", "repo", "phrasing", "repeats"})
NO_INTERVAL = frozenset({
    "cpu_seconds", "llm_seconds", "prompt_tokens", "completion_tokens", "n_llm_calls",
    "internal_error", "forbidden_hit", "gold_files_removed", "stable",
})
COST_METRICS = (
    "wall_seconds", "cpu_seconds", "llm_seconds", "prompt_tokens", "completion_tokens",
    "n_llm_calls",
)
RESOURCE_KEYS = (
    "peak_python_rss_mb", "peak_ollama_rss_mb", "peak_gpu_mem_mib", "max_gpu_util_pct",
)
POOLED = {
    "unsupported_claim_rate": ("claims_unsupported", "claims_total"),
    "final_unsupported_claim_rate": ("kept_unsupported", "kept_claims"),
}
PRIMARY = (
    ("fact_coverage", "multi_file"), ("human_correct", "multi_file"),
    ("impact_files_r@5", IMPACT), ("wall_seconds", "all"),
)
EXPLORATORY_METRICS = (
    "recall@5", "mrr", "fact_coverage", "auto_correct", "gold_coverage", "citation_correctness",
    "abstain_correct", "false_abstain", "answered", "impact_files_r@5", "impact_files_p@5",
    "impact_files_r@10", "test_exec_success", "human_correct",
)
EXPLORATORY_PAIRS = (("B4", "B2"), ("B4", "B3"), ("B3", "B2"), ("B2", "B1"))

GROUPS = {
    "all": lambda r: True,
    **{c: (lambda r, c=c: r["category"] == c) for c in CATEGORIES},
    "multi_file": lambda r: r["category"] in (CROSS_FILE, DEPENDENCY),
    "phrasing:paraphrase": lambda r: r["phrasing"] == "paraphrase",
    "phrasing:identifier": lambda r: r["phrasing"] == "identifier",
}


def seed_for(seed: int, *parts: str) -> int:
    """A seed that depends on the names, so each interval is reproducible on its own."""
    return (seed + zlib.crc32("|".join(parts).encode("utf-8"))) % (2**32)


def human_scores(rec: dict, human: dict) -> dict:
    if rec.get("status") == "error" or not any(c.get("kept") for c in rec.get("claims", [])):
        return {"human_correct": 0.0, "human_partial_or_better": 0.0}  # nothing to grade
    grade = human.get((rec["item"], rec["system"], rec["repeat"]))
    if grade is None:
        return {"human_correct": None, "human_partial_or_better": None}
    return {"human_correct": float(grade == "correct"),
            "human_partial_or_better": float(grade in ("correct", "partial"))}


def _aggregate(per_repeat: list[dict]) -> dict:
    names: list[str] = []
    for scores in per_repeat:
        names += [k for k in scores if k not in names]
    out: dict = {}
    for name in names:
        values = [s[name] for s in per_repeat if s.get(name) is not None]
        if not values:
            out[name] = None
        elif name in CLAIM_COUNTS:
            out[name] = float(sum(values))
        else:
            out[name] = sum(values) / len(values)
    return out


def _stable(records: list[dict]) -> float | None:
    if len(records) < 2:
        return None
    texts = {(r.get("answer_raw") or r.get("status", "")) for r in records}
    return float(len(texts) == 1)


def build_rows(
    run: RunData, human: dict | None = None, testexec: dict | None = None
) -> tuple[list[dict], list[str]]:
    """One row per (item, system): metrics averaged over repeats."""
    items = run.items
    grouped: dict[tuple, dict[int, dict]] = defaultdict(dict)
    notes: list[str] = []
    for rec in [*run.answers, *run.impacts]:
        if rec["item"] not in items:
            notes.append(f"a record for the unknown item {rec['item']} was ignored")
            continue
        grouped[(rec["item"], rec["system"])][rec["repeat"]] = rec
    order = {name: n for n, name in enumerate(run.systems)}
    rows = []
    for item_id, system in sorted(grouped, key=lambda k: (order.get(k[1], 99), k[0])):
        item = items[item_id]
        by_repeat = grouped[(item_id, system)]
        records = [by_repeat[r] for r in sorted(by_repeat)]
        per_repeat = []
        for rec in records:
            if rec["type"] == "impact":
                scores = impact_scores(item, rec)
            else:
                scores = answer_scores(item, rec)
                if item.answerable and human is not None:
                    scores.update(human_scores(rec, human))
                if item.category == DEBUGGING and testexec is not None:
                    scores["test_exec_success"] = testexec.get((item_id, system, rec["repeat"]))
            per_repeat.append(scores)
        row = {"item": item_id, "system": system, "category": item.category, "split": item.split,
               "repo": item.repo, "phrasing": item.phrasing, "repeats": len(records)}
        row.update(_aggregate(per_repeat))
        row["stable"] = _stable(records)
        rows.append(row)
    return rows, notes


def summarize(rows: list[dict], systems: list[str], seed: int, resamples: int) -> dict:
    names = sorted({k for r in rows for k in r if k not in META_KEYS and k not in CLAIM_COUNTS})
    result: dict = {}
    for system in systems:
        mine = [r for r in rows if r["system"] == system]
        result[system] = {}
        for group, predicate in GROUPS.items():
            members = [r for r in mine if predicate(r)]
            if not members:
                continue
            entry: dict = {"_n_items": len(members)}
            for name in names:
                values = [r[name] for r in members if r.get(name) is not None]
                if not values:
                    continue
                if name in NO_INTERVAL:
                    entry[name] = {"mean": sum(values) / len(values), "n": len(values)}
                else:
                    name_seed = seed_for(seed, system, group, name)
                    entry[name] = bootstrap_mean(values, name_seed, resamples)
            for pooled, (top, bottom) in POOLED.items():
                usable = [r for r in members if r.get(bottom) is not None]
                if usable:
                    ci = bootstrap_ratio([r[top] for r in usable], [r[bottom] for r in usable],
                                         seed_for(seed, system, group, pooled), resamples)
                    if ci is not None:
                        entry[pooled] = {**ci, "claims": sum(r[bottom] for r in usable)}
            result[system][group] = entry
    return result


def cost_summary(rows: list[dict], systems: list[str]) -> dict:
    result: dict = {}
    for system in systems:
        mine = [r for r in rows if r["system"] == system]
        result[system] = {
            group: {m: describe(r.get(m) for r in mine if GROUPS[group](r)) for m in COST_METRICS}
            for group in ("all", *CATEGORIES)
            if any(GROUPS[group](r) for r in mine)
        }
    return result


def resource_summary(answers: list[dict]) -> dict:
    """Peak resources from a sampled pass (empty when the run was not sampled)."""
    found: dict = {}
    for rec in answers:
        for call in (rec.get("llm") or {}).get("calls", []):
            resources = (call.get("options") or {}).get("resources")
            if not resources:
                continue
            entry = found.setdefault(rec["system"], {"calls": 0})
            entry["calls"] += 1
            for key in RESOURCE_KEYS:
                value = resources.get(key)
                if value is not None:
                    entry[key] = max(entry.get(key, value), value)
    return found


def compare(rows, first, second, metric, group, seed, resamples) -> dict | None:
    predicate = GROUPS[group]
    a = {r["item"]: r.get(metric) for r in rows if r["system"] == first and predicate(r)}
    b = {r["item"]: r.get(metric) for r in rows if r["system"] == second and predicate(r)}
    return paired_comparison(a, b, seed_for(seed, first, second, metric, group), resamples)


def comparisons(rows: list[dict], systems: list[str], seed: int, resamples: int) -> list[dict]:
    present = set(systems)
    metrics_seen = {k for r in rows for k, v in r.items() if v is not None}
    found, done = [], set()
    plan = [("B4", "B2", m, g, True) for m, g in PRIMARY]
    for first, second in EXPLORATORY_PAIRS:
        for metric in EXPLORATORY_METRICS:
            for group in ("multi_file", *CATEGORIES, "all"):
                plan.append((first, second, metric, group, False))
    for first, second, metric, group, primary in plan:
        key = (first, second, metric, group)
        skip = first not in present or second not in present or metric not in metrics_seen
        if key in done or skip:
            continue
        result = compare(rows, first, second, metric, group, seed, resamples)
        if result is None:
            continue
        done.add(key)
        found.append({"first": first, "second": second, "metric": metric, "group": group,
                      "primary": primary, **result})
    return found


def make_warnings(
    run: RunData, rows: list[dict], human: dict | None, extra: list[str]
) -> list[str]:
    header = run.header
    warnings = list(run.warnings) + extra
    if header.get("mock"):
        warnings.insert(
            0,
            "MOCK RUN: the answers are canned text from a fake provider; "
            "these are NOT research results",
        )
    if not header.get("labels_verified", False):
        warnings.append(
            "development run: some gold labels are not verified, so no number here is a result"
        )
    splits = {r["split"] for r in rows}
    if "test" not in splits:
        warnings.append("no test-split items: these are development numbers, not held-out results")
    elif "dev" in splits:
        warnings.append("dev and test items are mixed in one analysis; report them separately")
    if not any(r.get("repeats", 1) > 1 for r in rows):
        warnings.append("single repeat: nondeterminism of the model was not measured")
    errors = defaultdict(float)
    for r in rows:
        errors[r["system"]] += (r.get("error") or 0.0) + (r.get("internal_error") or 0.0)
    for system, count in sorted(errors.items()):
        if count:
            warnings.append(
                f"{system} had {int(count)} error record(s); "
                "they count as failures on answerable questions"
            )
    first = run.systems[0] if run.systems else None
    for category in CATEGORIES:
        n = sum(1 for r in rows if r["system"] == first and r["category"] == category)
        if 0 < n < THIN_GROUP:
            warnings.append(
                f"{category}: only {n} item(s); too few for category-level conclusions"
            )
    if any((r.get("gold_files_removed") or 0) > 0 for r in rows):
        warnings.append(
            "a gold affected-file list includes files the diff itself edits; "
            "they were removed from gold"
        )
    if human is None:
        warnings.append(
            "no human grades were provided: correctness uses the automatic "
            "location-based proxy only"
        )
    return list(dict.fromkeys(warnings))


def analyze(
    run_dir: str | Path, seed: int = DEFAULT_SEED, resamples: int = 10_000,
    human: dict | None = None, audit: dict | None = None,
    testexec_path: str | Path | None = None,
) -> dict:
    run = load_run(run_dir)
    testexec = load_testexec(testexec_path) if testexec_path else None
    testexec_data = None
    if testexec_path:
        testexec_data = json.loads(Path(testexec_path).read_text(encoding="utf-8"))
    rows, notes = build_rows(run, human, testexec)
    systems = run.systems
    header = run.header
    return {
        "analysis_version": ANALYSIS_VERSION, "seed": seed, "resamples": resamples,
        "run": {
            "run_id": header.get("run_id"), "fingerprint": header.get("fingerprint"),
            "mock": header.get("mock"), "labels_verified": header.get("labels_verified"),
            "systems": systems, "rules": header.get("rules"),
            "benchmark": header.get("benchmark"), "repos": header.get("repos"),
            "llm": (header.get("environment") or {}).get("llm"),
            "ollama": (header.get("environment") or {}).get("ollama"),
            "embedding_model": header.get("embedding_model"),
            "environment": header.get("environment"),
        },
        "warnings": make_warnings(run, rows, human, notes),
        "per_item": rows,
        "summary": summarize(rows, systems, seed, resamples),
        "comparisons": comparisons(rows, systems, seed, resamples),
        "cost": cost_summary(rows, systems),
        "resources": resource_summary(run.answers),
        "index": run.repo_index,
        "testexec": testexec_data,
        "audit": audit_summary(audit) if audit else None,
    }


def write_outputs(result: dict, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "analysis.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = result["per_item"]
    names = sorted({k for r in rows for k in r} - META_KEYS)
    columns = ["item", "system", "category", "split", "repo", "phrasing", "repeats", *names]
    csv_path = out / "per_item.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in columns})
    return json_path, csv_path