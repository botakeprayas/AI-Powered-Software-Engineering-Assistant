"""Per-record metrics for the Phase 9 experiments. Every function is pure: it reads one logged
record and the benchmark item the human labeled, and returns numbers, or None where a metric is
not defined for that record (None is never silently turned into 0).
"""

from __future__ import annotations

from collections.abc import Sequence

from core.experiments.benchmark import Item

KS = (1, 3, 5, 8, 10)
IMPACT_NS = (3, 5, 10, 0)  # 0 = the whole stored list
TEST_NS = (5, 10, 0)
CLAIM_COUNTS = ("claims_total", "claims_unsupported", "kept_claims", "kept_unsupported")


def n_label(n: int) -> str:
    return "all" if n == 0 else str(n)


def overlaps(entry: dict, gold) -> bool:
    """Same file and at least one shared line. `gold` is a GoldEvidence."""
    return (
        entry["file"] == gold.file
        and entry["start"] <= gold.end_line
        and gold.start_line <= entry["end"]
    )


def retrieval_scores(gold: Sequence, retrieved: Sequence[dict], ks: Sequence[int] = KS) -> dict:
    """Recall@k (share of gold locations hit by the top k) and the reciprocal rank."""
    ordered = sorted(retrieved, key=lambda r: r["rank"])
    scores: dict = {}
    for k in ks:
        top = ordered[:k]
        found = sum(1 for g in gold if any(overlaps(r, g) for r in top))
        scores[f"recall@{k}"] = found / len(gold)
    scores["mrr"] = 0.0
    for entry in ordered:
        if any(overlaps(entry, g) for g in gold):
            scores["mrr"] = 1.0 / entry["rank"]
            break
    return scores


def kept_claims(rec: dict) -> list[dict]:
    return [c for c in rec.get("claims", []) if c.get("kept")]


def cited_evidence(rec: dict) -> list[dict]:
    """The distinct excerpts cited by the claims that are part of the final answer."""
    by_id = {e["id"]: e for e in rec.get("evidence", [])}
    found: list[str] = []
    for claim in kept_claims(rec):
        for evidence_id in claim.get("evidence_ids", []):
            if evidence_id in by_id and evidence_id not in found:
                found.append(evidence_id)
    return [by_id[i] for i in found]


def cost_scores(rec: dict) -> dict:
    timing = rec.get("timing") or {}
    llm = rec.get("llm") or {}
    timed = bool(llm.get("all_timed")) and (llm.get("n_calls") or 0) > 0
    calls = llm.get("n_calls")
    return {
        "wall_seconds": timing.get("wall_seconds"),
        "cpu_seconds": timing.get("cpu_seconds"),
        "llm_seconds": llm.get("llm_seconds") if timed else None,
        "prompt_tokens": llm.get("prompt_tokens") if timed else None,
        "completion_tokens": llm.get("completion_tokens") if timed else None,
        "n_llm_calls": float(calls) if calls is not None else None,
    }


def answer_scores(item: Item, rec: dict, ks: Sequence[int] = KS) -> dict:
    """Scores for one answer record (any category except impact)."""
    error = rec.get("status") == "error"
    kept = kept_claims(rec)
    cited = cited_evidence(rec)
    claims = rec.get("claims", [])
    scores: dict = {
        "error": float(error),
        "internal_error": float(bool(rec.get("internal_error"))),
        "answered": float(bool(kept)),
        "claims_total": float(len(claims)),
        "claims_unsupported": float(sum(1 for c in claims if c.get("verdict") == "unsupported")),
        "kept_claims": float(len(kept)),
        "kept_unsupported": float(sum(1 for c in kept if c.get("verdict") == "unsupported")),
    }
    scores.update(cost_scores(rec))
    if not item.answerable:
        scores["abstain_correct"] = None if error else float(bool(rec.get("abstained")))
        return scores
    scores["false_abstain"] = None if error else float(bool(rec.get("abstained")))
    gold = list(item.evidence)
    if gold:
        scores.update(retrieval_scores(gold, rec.get("retrieved", []), ks))
        right = sum(1 for e in cited if any(overlaps(e, g) for g in gold))
        scores["citation_correctness"] = right / len(cited) if cited else None
        hit = sum(1 for g in gold if any(overlaps(e, g) for e in cited))
        scores["gold_coverage"] = hit / len(gold)
    if item.facts and gold:
        by_gold = {g.id: g for g in gold}
        covered = 0
        for fact in item.facts:
            targets = [by_gold[i] for i in fact.evidence if i in by_gold]
            if any(any(overlaps(e, g) for g in targets) for e in cited):
                covered += 1
        coverage = covered / len(item.facts)
        text = " ".join(c.get("text", "").lower() for c in kept)
        forbidden = any(phrase.lower() in text for phrase in item.forbidden)
        scores["fact_coverage"] = coverage
        scores["forbidden_hit"] = float(forbidden)
        scores["auto_correct"] = float(coverage == 1.0 and not forbidden)
    if item.debug is not None:
        cause = item.debug.root_cause
        scores["root_cause_cited"] = float(any(overlaps(e, cause) for e in cited))
        ordered = sorted(rec.get("retrieved", []), key=lambda r: r["rank"])
        for k in (5, 8):
            scores[f"root_cause_hit@{k}"] = float(any(overlaps(r, cause) for r in ordered[:k]))
    return scores


def prf(
    predicted: Sequence[str], gold: set[str]
) -> tuple[float | None, float | None, float | None]:
    """Precision, recall and F1. Precision is None when nothing was predicted."""
    pred = list(dict.fromkeys(predicted))
    hits = sum(1 for p in pred if p in gold)
    precision = hits / len(pred) if pred else None
    recall = hits / len(gold) if gold else None
    if not gold:
        return precision, None, None
    if hits == 0:
        return precision, recall, 0.0
    return precision, recall, 2 * precision * recall / (precision + recall)


def _put(scores: dict, stem: str, values: tuple, suffix: str = "") -> None:
    """stem 'impact_files' + suffix '@5' -> impact_files_p@5, impact_files_r@5, impact_files_f1@5."""
    for kind, value in zip(("p", "r", "f1"), values, strict=True):
        scores[f"{stem}_{kind}{suffix}"] = value


def impact_scores(item: Item, rec: dict) -> dict:
    """Scores for one impact record: affected files and tests against the human gold."""
    scores: dict = {
        "error": float(rec.get("status") == "error"),
        "internal_error": float(bool(rec.get("internal_error"))),
    }
    scores.update(cost_scores(rec))
    impact = item.impact
    edited = {m["path"] for m in rec.get("mapping", [])}
    gold_files = set(impact.affected_files) - edited
    gold_tests = {t for t in impact.affected_tests if t.split("::")[0] not in edited}
    gold_test_files = {t.split("::")[0] for t in gold_tests}
    scores["gold_files_removed"] = float(len(set(impact.affected_files) & edited))
    files = sorted(rec.get("files", []), key=lambda f: f["rank"])
    paths = [f["path"] for f in files]
    for n in IMPACT_NS:
        chosen = paths if n == 0 else paths[:n]
        _put(scores, "impact_files", prf(chosen, gold_files), f"@{n_label(n)}")
    if rec.get("graph"):
        known = [f["path"] for f in files if f.get("status") == "known"]
        _put(scores, "impact_files_known", prf(known, gold_files))
    ranked = sorted(rec.get("tests", []), key=lambda t: t["rank"])
    tests = [t for t in ranked if t.get("status") != "changed"]
    ids = [t["id"] for t in tests]
    test_files = list(dict.fromkeys(i.split("::")[0] for i in ids))
    for n in TEST_NS:
        label = n_label(n)
        chosen = test_files if n == 0 else test_files[:n]
        _put(scores, "impact_tests_file", prf(chosen, gold_test_files), f"@{label}")
        top = set(ids if n == 0 else ids[:n])
        found = len(top & gold_tests) / len(gold_tests) if gold_tests else None
        scores[f"impact_tests_node_r@{label}"] = found
    if rec.get("graph"):
        known_files = [t["id"].split("::")[0] for t in tests if t.get("status") == "known"]
        unique = list(dict.fromkeys(known_files))
        _put(scores, "impact_tests_known_file", prf(unique, gold_test_files))
    return scores