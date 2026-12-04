"""Error analysis: which items B4 lost, and why (heuristic hints), plus determinism.

The tags are deterministic hints for a human reader, not conclusions. A loss is an item where the
first system's primary metric is below the second's. Every loss is listed; wins and ties are
sampled (seeded), so the report shows regressions as prominently as improvements.
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

from core.experiments.benchmark import Item
from core.experiments.metrics import overlaps
from core.experiments.rundata import RunData

PRIMARY = {"unanswerable": "abstain_correct", "impact": "impact_files_r@5"}
TOLERANCE = 1e-9
MAX_TAGS = 8


def primary_metric(category: str) -> str:
    return PRIMARY.get(category, "fact_coverage")


def outcome(first: float | None, second: float | None) -> str:
    if first is None or second is None:
        return "missing"
    if first > second + TOLERANCE:
        return "win"
    if first < second - TOLERANCE:
        return "loss"
    return "tie_both_ok" if first >= 1.0 - TOLERANCE else "tie_both_fail"


def _hit(entries, gold) -> bool:
    return any(overlaps(e, g) for e in entries for g in gold)


def _claim_cites_gold(rec: dict, label: str, gold) -> bool:
    by_id = {e["id"]: e for e in rec.get("evidence", [])}
    for claim in rec.get("claims", []):
        if claim["label"] == label:
            return _hit([by_id[i] for i in claim.get("evidence_ids", []) if i in by_id], gold)
    return False


def diagnose_answer(item: Item, rec: dict, other: dict | None = None) -> list[str]:
    if rec.get("status") == "error":
        return ["error"]
    if not item.answerable:
        return [] if rec.get("abstained") else ["answered_unanswerable"]
    gold = list(item.evidence)
    evidence = rec.get("evidence", [])
    tags: list[str] = []
    if rec.get("abstained"):
        tags.append(f"abstained_by_{rec.get('abstained_by') or 'unknown'}")
        if any(_claim_cites_gold(rec, r["label"], gold) for r in rec.get("removed_claims", [])):
            tags.append("validation_removed_gold_citing_claim")
    if gold and not _hit(evidence, gold):
        tags.append("retrieval_miss")
        if rec.get("graph") and other is not None and _hit(other.get("evidence", []), gold):
            tags.append("gold_displaced_by_graph")
    kept = [c for c in rec.get("claims", []) if c.get("kept")]
    cites_gold = any(_claim_cites_gold(rec, c["label"], gold) for c in kept)
    if gold and _hit(evidence, gold) and kept and not cites_gold:
        tags.append("cited_wrong_code")
    return tags[:MAX_TAGS] or ["partial_coverage"]


def diagnose_impact(item: Item, rec: dict) -> list[str]:
    if rec.get("status") == "error":
        return ["error"]
    tags = [] if rec.get("changed_units") else ["no_changed_code_mapped"]
    edited = {m["path"] for m in rec.get("mapping", [])}
    status = {f["path"]: f.get("status") for f in rec.get("files", [])}
    for path in sorted(set(item.impact.affected_files) - edited):
        if path not in status:
            tags.append(f"gold_file_not_predicted:{path}")
        elif status[path] == "inferred":
            tags.append(f"gold_file_only_inferred:{path}")
    return tags[:MAX_TAGS]


def _records(run: RunData) -> dict[tuple, dict]:
    chosen: dict[tuple, dict] = {}
    for rec in [*run.answers, *run.impacts]:
        key = (rec["item"], rec["system"])
        if key not in chosen or rec["repeat"] < chosen[key]["repeat"]:
            chosen[key] = rec
    return chosen


def analyze_errors(
    run: RunData, rows: list[dict], first: str, second: str, seed: int = 0, per_bucket: int = 5
) -> list[dict]:
    items = run.items
    by_row = {(r["item"], r["system"]): r for r in rows}
    records = _records(run)
    cases: list[dict] = []
    for item_id in sorted({r["item"] for r in rows}):
        a, b = by_row.get((item_id, first)), by_row.get((item_id, second))
        if a is None or b is None or item_id not in items:
            continue
        item = items[item_id]
        metric = primary_metric(item.category)
        va, vb = a.get(metric), b.get(metric)
        kind = outcome(va, vb)
        ra, rb = records.get((item_id, first)), records.get((item_id, second))
        tags: list[str] = []
        if ra is not None and rb is not None and kind in ("loss", "tie_both_fail", "missing"):
            tags = (diagnose_impact(item, ra) if item.category == "impact"
                    else diagnose_answer(item, ra, rb))
        elif ra is not None and rb is not None and kind == "win":
            diag = (diagnose_impact(item, rb) if item.category == "impact"
                    else diagnose_answer(item, rb, ra))
            tags = [f"baseline:{t}" for t in diag]
        cases.append({
            "item": item_id, "category": item.category, "repo": item.repo,
            "phrasing": item.phrasing, "metric": metric, "first": first, "second": second,
            "first_value": va, "second_value": vb, "outcome": kind, "tags": tags,
            "question": item.question,
        })
    rng = random.Random(seed)
    kept = [c for c in cases if c["outcome"] in ("loss", "missing")]
    for bucket in ("win", "tie_both_fail", "tie_both_ok"):
        pool = [c for c in cases if c["outcome"] == bucket]
        kept += rng.sample(pool, min(per_bucket, len(pool)))
    return sorted(kept, key=lambda c: (c["outcome"] != "loss", c["outcome"], c["item"]))


def tag_counts(cases: list[dict], outcomes=("loss",)) -> dict[str, int]:
    counter = Counter(t.split(":")[0] for c in cases if c["outcome"] in outcomes for t in c["tags"])
    return dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def write_cases_csv(cases: list[dict], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    columns = ["outcome", "item", "category", "repo", "phrasing", "metric", "first", "second",
               "first_value", "second_value", "tags", "question"]
    with open(target, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for case in cases:
            writer.writerow({**{k: case.get(k) for k in columns}, "tags": "; ".join(case["tags"])})
    return target


def determinism_summary(analysis: dict) -> dict:
    run = analysis["run"]
    rows = analysis["per_item"]
    systems: dict[str, dict] = {}
    for system in run["systems"]:
        repeated = [r for r in rows if r["system"] == system and r.get("repeats", 1) > 1]
        unstable = sorted(r["item"] for r in repeated if r.get("stable") != 1.0)
        systems[system] = {"items_repeated": len(repeated),
                           "stable": len(repeated) - len(unstable), "unstable": unstable}
    return {"measured": any(r.get("repeats", 1) > 1 for r in rows),
            "seed": (run.get("rules") or {}).get("seed"), "ollama": run.get("ollama"),
            "systems": systems}