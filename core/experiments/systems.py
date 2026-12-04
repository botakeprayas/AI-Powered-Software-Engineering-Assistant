"""The systems compared in Phase 9. Every system gets the same question, the same index, the
same Rules and the same LLM settings. They differ only in what the specification says."""

from __future__ import annotations

import hashlib
import re
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from core.bugs.mapping import is_test_path
from core.bugs.prompt import build_test_prompt, build_test_retry_prompt
from core.bugs.proposal import DRAFT_READY, build_regression_draft
from core.chat.models import (
    STATUS_ANSWERED,
    STATUS_INSUFFICIENT,
    STATUS_PARTIAL,
    Evidence,
    QAConfig,
    RepoInfo,
)
from core.chat.parsing import build_answer
from core.chat.prompt import build_prompt
from core.chat.qa import TRUNCATION_MARKER
from core.experiments.benchmark import DEBUGGING, Item
from core.experiments.config import Rules
from core.experiments.llm import MeteredLLM, summarize_calls
from core.experiments.repos import RepoContext
from core.graph.expand import ExpansionConfig, ExpansionResult, GraphEvidence, expand_evidence
from core.graph.prompt import build_graph_prompt
from core.impact.analyze import ImpactConfig, analyze_impact
from core.impact.changes import map_diff
from core.impact.diff_parser import parse_diff
from core.impact.signals import NoSignals
from core.impact.traverse import INFERRED, KNOWN
from core.validation.config import ValidationConfig
from core.validation.models import UNSUPPORTED
from core.validation.report import validate_answer
from services.llm_service import LLMError

TEST_KINDS = ("function", "method", "async_function", "async_method")
RRF_K = 60  # the same constant the hybrid retriever uses
# Rule-based validation only (no judge). The retrieval-score rule is off because graph
# neighbours have no retrieval score; it is off for every system, so the instrument is equal.
VALIDATION_RULES = replace(
    ValidationConfig(), judge_enabled=False, log_enabled=False, min_strong_evidence=0
)


@dataclass(frozen=True)
class SystemSpec:
    name: str
    mode: str  # keyword | semantic | hybrid
    graph: bool  # add confirmed graph neighbours (and use the graph prompt)
    validate: bool  # remove claims that validation marks unsupported
    description: str


SYSTEMS = {
    spec.name: spec
    for spec in (
        SystemSpec("B1", "keyword", False, False, "keyword (BM25) retrieval + LLM"),
        SystemSpec("B2", "semantic", False, False, "semantic retrieval + LLM"),
        SystemSpec("B3", "hybrid", False, False, "hybrid (RRF) retrieval + LLM"),
        SystemSpec("B4", "hybrid", True, True, "hybrid + graph expansion + validation"),
        SystemSpec("B4a", "hybrid", True, False, "ablation: hybrid + graph expansion"),
        SystemSpec("B4b", "hybrid", False, True, "ablation: hybrid + validation"),
    )
}
REQUIRED = ("B1", "B2", "B3", "B4")


class _Clock:
    """Wall time, process CPU time (this Python process only) and named laps."""

    def __init__(self) -> None:
        self.laps: dict[str, float] = defaultdict(float)
        self._wall = time.perf_counter()
        self._cpu = time.process_time()

    @contextmanager
    def __call__(self, name: str):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.laps[name] += time.perf_counter() - started

    def totals(self) -> dict:
        found = {
            "wall_seconds": time.perf_counter() - self._wall,
            "cpu_seconds": time.process_time() - self._cpu,
        }
        found.update({f"{name}_seconds": value for name, value in self.laps.items()})
        return found


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def question_text(item: Item, base_dir: Path, rules: Rules) -> str:
    """The text every system receives. Debugging questions carry their traceback."""
    text = item.question
    if item.category == DEBUGGING and item.debug is not None:
        base = Path(base_dir).resolve()
        path = (base / item.debug.traceback_file).resolve()
        trace = ""
        if base in path.parents:
            try:
                trace = path.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                trace = ""
        trace = trace.strip()[: rules.traceback_chars]
        if trace:
            text += "\n\nTraceback:\n" + trace
    return text


def build_evidence(results, limit: int, rules: Rules, start_id: int = 1) -> list[Evidence]:
    """The top results as prompt excerpts, within the slot and character budget. No relevance
    gate: every system gets the same rule (the model may abstain by itself)."""
    found: list[Evidence] = []
    used = 0
    for hit in results:
        if len(found) >= limit:
            break
        code = hit.symbol.code
        cut = len(code) > rules.max_code_chars
        if cut:
            code = code[: rules.max_code_chars].rstrip() + TRUNCATION_MARKER
        if found and used + len(code) > rules.max_total_chars:
            break
        used += len(code)
        found.append(
            Evidence(
                id=f"E{start_id + len(found)}", symbol=hit.symbol, code=code, code_truncated=cut,
                semantic_score=hit.semantic_score, keyword_rank=hit.keyword_rank,
                keyword_score=hit.keyword_score,
            )
        )
    return found


def evidence_record(item: Evidence, rules: Rules) -> dict:
    symbol = item.symbol
    graph = isinstance(item, GraphEvidence)
    record = {
        "id": item.id, "key": symbol.key, "file": symbol.file, "start": symbol.start_line,
        "end": symbol.end_line, "kind": symbol.kind, "qualname": symbol.qualname,
        "source": "graph" if graph else "retrieval", "code_sha256": sha(item.code),
        "code_chars": len(item.code), "truncated": item.code_truncated,
        "semantic_score": item.semantic_score, "keyword_rank": item.keyword_rank,
        "keyword_score": item.keyword_score,
    }
    if graph:
        record["via"] = item.via
    if rules.log_code:
        record["code"] = item.code
    return record


def ranked_list(spec: SystemSpec, results, evidence: list[Evidence], rules: Rules) -> list[dict]:
    """The ranked list used for Recall@k and MRR. Graph systems list their evidence first
    (hybrid seeds, then graph neighbours), then the remaining hybrid results."""
    rows = []
    seen: set[str] = set()
    if spec.graph:
        for ev in evidence:
            source = "graph" if isinstance(ev, GraphEvidence) else "retrieval"
            rows.append((ev.symbol, source, ev.semantic_score, ev.keyword_rank, ev.keyword_score))
            seen.add(ev.symbol.key)
    for hit in results:
        if hit.symbol.key not in seen:
            seen.add(hit.symbol.key)
            rows.append(
                (hit.symbol, "retrieval", hit.semantic_score, hit.keyword_rank, hit.keyword_score)
            )
    in_prompt = {ev.symbol.key for ev in evidence}
    return [
        {
            "rank": rank, "key": sym.key, "file": sym.file, "start": sym.start_line,
            "end": sym.end_line, "kind": sym.kind, "qualname": sym.qualname, "source": source,
            "semantic_score": sem, "keyword_rank": kr, "keyword_score": ks,
            "in_prompt": sym.key in in_prompt,
        }
        for rank, (sym, source, sem, kr, ks) in enumerate(rows[: rules.retrieval_depth], start=1)
    ]


def claim_rows(answer, report, kept: set[str]) -> list[dict]:
    verdicts = {c.label: c for c in report.claims} if report is not None else {}
    where = {e.id: e.location for e in answer.evidence}
    rows = []
    for kind, claims, prefix in (
        ("fact", answer.facts, "F"), ("inference", answer.inferences, "I"),
    ):
        for number, claim in enumerate(claims, start=1):
            label = f"{prefix}{number}"
            check = verdicts.get(label)
            rows.append(
                {
                    "label": label, "kind": kind, "text": claim.text,
                    "evidence_ids": list(claim.evidence_ids),
                    "locations": [where[i] for i in claim.evidence_ids if i in where],
                    "verdict": check.final if check else None,
                    "basis": check.basis if check else "", "kept": label in kept,
                }
            )
    return rows


def validation_record(report) -> dict | None:
    if report is None:
        return None
    return {
        "level": report.policy.level if report.policy else None,
        "counts": report.counts(),
        "claims": [
            {"label": c.label, "kind": c.kind, "final": c.final, "basis": c.basis,
             "rule": c.rule_verdict, "reasons": list(c.reasons)}
            for c in report.claims
        ],
        "citations": [{"id": c.evidence_id, "status": c.status} for c in report.citations],
        "notes": list(report.notes),
    }


def hypothesis_text(rows: list[dict]) -> str:
    def block(kind: str) -> str:
        lines = [
            f"- {r['text']} [{', '.join(r['evidence_ids'])}]"
            for r in rows if r["kind"] == kind and r["kept"]
        ]
        return "\n".join(lines) or "- none"

    return f"FACTS:\n{block('fact')}\nHYPOTHESIS AND INFERENCES:\n{block('inference')}"


def draft_test(llm, rules: Rules, item: Item, spec: SystemSpec, rows, evidence, repo) -> dict:
    """The debugging step every system performs: write a regression test from its own answer
    (same prompts, one retry). It is only logged here. Part 3 runs it against the gold patch."""
    if not any(r["kept"] for r in rows):
        return {"status": "skipped", "reason": "there were no claims to base a test on",
                "attempts": 0}
    slug = re.sub(r"[^a-z0-9_]+", "_", f"{item.id}_{spec.name}".lower()).strip("_")
    base = build_test_prompt(hypothesis_text(rows), evidence, "", slug)
    prompt, text, draft, attempt = base, "", None, 0
    for attempt in (1, 2):
        try:
            response = llm.generate(
                prompt.user, system=prompt.system, temperature=rules.temperature,
                max_tokens=rules.max_answer_tokens,
            )
        except LLMError as exc:
            return {"status": "error", "error": str(exc), "attempts": attempt}
        text = response.text
        draft = build_regression_draft(text, slug, lambda rel: (repo.root / rel).exists())
        if draft.status == DRAFT_READY:
            break
        if attempt == 1:
            if draft.problems:
                why = "It was rejected: " + " ".join(draft.problems)
            else:
                why = "It declined: " + (draft.reason or "no reason was given")
            prompt = build_test_retry_prompt(base, why)
    return {
        "status": draft.status, "path": draft.path, "code": draft.code,
        "problems": list(draft.problems), "reason": draft.reason, "attempts": attempt,
        "raw": text[:4000],
    }


def _expand(seeds: list[Evidence], repo: RepoContext, rules: Rules, out: dict):
    config = ExpansionConfig(
        depth=rules.graph_depth, max_per_direction=rules.graph_per_direction,
        max_added=rules.evidence_slots - rules.seed_slots, max_seeds=min(3, rules.seed_slots),
        max_total_chars=rules.max_total_chars,
    )
    try:
        qa_config = QAConfig(max_code_chars=rules.max_code_chars)
        return expand_evidence(repo.graph_context, seeds, qa_config, config)
    except Exception as exc:  # noqa: BLE001 - as in the Phase 4 engine: fall back to search only
        out["warnings"].append(f"graph expansion failed ({type(exc).__name__}); search only")
        return ExpansionResult()


def _answer_into(out, spec, item, question, repo, rules, llm, clock) -> None:
    with clock("retrieval"):
        results = repo.engine.search(question, mode=spec.mode, top_k=rules.retrieval_depth)
    expansion = None
    if spec.graph:
        seeds = build_evidence(results, rules.seed_slots, rules)
        with clock("expansion"):
            expansion = _expand(seeds, repo, rules, out)
        evidence = [*seeds, *expansion.evidence]
    else:
        evidence = build_evidence(results, rules.evidence_slots, rules)
    out["retrieved"] = ranked_list(spec, results, evidence, rules)
    out["evidence"] = [evidence_record(e, rules) for e in evidence]
    info = RepoInfo(repo.root.name, repo.symbol_count)
    if expansion is not None:
        prompt = build_graph_prompt(question, evidence, info, expansion)
    else:
        prompt = build_prompt(question, evidence, info)
    out["prompt_chars"] = len(prompt.system) + len(prompt.user)
    with clock("llm"):
        response = llm.generate(
            prompt.user, system=prompt.system, temperature=rules.temperature,
            max_tokens=rules.max_answer_tokens,
        )
    out["answer_raw"] = response.text
    answer = build_answer(item.question, response, evidence)
    out["warnings"] += list(answer.warnings)
    with clock("validation"):
        report = validate_answer(answer, repo.snapshot, VALIDATION_RULES, None)
    out["validation"] = validation_record(report)

    labels = [f"F{n}" for n in range(1, len(answer.facts) + 1)]
    labels += [f"I{n}" for n in range(1, len(answer.inferences) + 1)]
    flagged = {c.label for c in report.claims if c.final == UNSUPPORTED}
    kept = set(labels) - flagged if spec.validate else set(labels)
    status, by = answer.status, ""
    if spec.validate and flagged:
        if not kept and status in (STATUS_ANSWERED, STATUS_PARTIAL):
            status, by = STATUS_INSUFFICIENT, "validation"
        elif status == STATUS_ANSWERED:
            status = STATUS_PARTIAL
    if status == STATUS_INSUFFICIENT and not by:
        by = "model"
    rows = claim_rows(answer, report, kept)
    out.update(status=status, abstained=status == STATUS_INSUFFICIENT, abstained_by=by, claims=rows)
    if spec.validate:
        checks = {c.label: c for c in report.claims}
        out["removed_claims"] = [
            {"label": r["label"], "kind": r["kind"], "text": r["text"],
             "reasons": list(checks[r["label"]].reasons)}
            for r in rows if r["label"] in flagged
        ]
    if item.category == DEBUGGING and rules.debug_tests:
        out["test_draft"] = draft_test(llm, rules, item, spec, rows, evidence, repo)


def answer_item(
    spec: SystemSpec, item: Item, question: str, repo: RepoContext, rules: Rules, llm: MeteredLLM
) -> dict:
    """Answer one question with one system. LLM failures become an error record."""
    clock = _Clock()
    llm.drain()
    out: dict = {
        "method": spec.description, "mode": spec.mode, "graph": spec.graph,
        "validate_filter": spec.validate, "status": "error", "abstained": False,
        "abstained_by": "", "error": "", "internal_error": False, "warnings": [],
        "retrieved": [], "evidence": [], "claims": [], "removed_claims": [],
        "validation": None, "answer_raw": "", "prompt_chars": 0, "test_draft": None,
    }
    try:
        _answer_into(out, spec, item, question, repo, rules, llm, clock)
    except LLMError as exc:
        out["status"], out["error"] = "error", str(exc)
    calls = llm.drain()
    out["timing"] = clock.totals()
    out["llm"] = {"calls": [c.to_dict() for c in calls], **summarize_calls(calls)}
    return out


def _graph_prediction(out: dict, changes, repo: RepoContext, changed: set[str], rules: Rules):
    report = analyze_impact(changes, repo.graph_context, repo.view, ImpactConfig(), NoSignals())
    out["notes"] += list(report.notes)
    files: list[dict] = []
    seen: set[str] = set()
    for status, group in ((KNOWN, report.affected_known), (INFERRED, report.affected_inferred)):
        for entry in sorted(group, key=lambda f: (f.min_depth, f.path)):
            if entry.path in changed or entry.path in seen or is_test_path(entry.path):
                continue
            seen.add(entry.path)
            reason = entry.reasons[0] if entry.reasons else ""
            files.append({"path": entry.path, "status": status, "depth": entry.min_depth,
                          "why": reason})
    out["files"] = [dict(f, rank=n) for n, f in enumerate(files[: rules.impact_store_cap], 1)]
    tests = [
        {"id": t.id, "status": t.status, "depth": t.depth, "why": t.reason} for t in report.tests
    ]
    out["tests"] = [dict(t, rank=n) for n, t in enumerate(tests[: rules.impact_store_cap], 1)]


def _retrieval_prediction(out: dict, spec, units, repo: RepoContext, changed, rules: Rules):
    file_scores: dict[str, float] = defaultdict(float)
    test_scores: dict[str, float] = defaultdict(float)
    why: dict[str, str] = {}
    for unit in units:
        symbol = repo.graph_context.symbols.get(unit.key)
        query = unit.qualname if symbol is None else f"{unit.qualname}\n{symbol.code[:600]}"
        hits = repo.engine.search(query, mode=spec.mode, top_k=rules.impact_search_depth)
        for rank, hit in enumerate(hits, start=1):
            sym = hit.symbol
            if sym.file in changed:
                continue
            weight = 1.0 / (RRF_K + rank)
            if is_test_path(sym.file):
                if sym.kind in TEST_KINDS and sym.name.startswith("test"):
                    test_id = f"{sym.file}::{sym.qualname.replace('.', '::')}"
                    test_scores[test_id] += weight
                    why.setdefault(test_id, f"rank {rank} for {unit.qualname}")
            else:
                file_scores[sym.file] += weight
                why.setdefault(sym.file, f"{sym.qualname} is rank {rank} for {unit.qualname}")
    files = sorted(file_scores, key=lambda f: (-file_scores[f], f))[: rules.impact_store_cap]
    tests = sorted(test_scores, key=lambda t: (-test_scores[t], t))[: rules.impact_store_cap]
    out["files"] = [
        {"path": p, "rank": n, "status": "retrieved", "depth": None, "why": why[p]}
        for n, p in enumerate(files, start=1)
    ]
    out["tests"] = [
        {"id": t, "rank": n, "status": "retrieved", "depth": None, "why": why[t]}
        for n, t in enumerate(tests, start=1)
    ]


def impact_item(
    spec: SystemSpec, item: Item, diff_text: str, repo: RepoContext, rules: Rules
) -> dict:
    """Predict the files and tests a diff affects. No LLM is used by any system."""
    clock = _Clock()
    out: dict = {
        "method": "phase7_graph" if spec.graph else "retrieval", "mode": spec.mode,
        "graph": spec.graph, "base": item.impact.base, "changed_units": [], "files": [],
        "tests": [], "notes": [], "mapping": [], "llm": None,
    }
    with clock("mapping"):
        changes = map_diff(parse_diff(diff_text), repo.view, item.impact.base)
    out["notes"] += list(changes.warnings)
    out["mapping"] = [
        {"path": c.path, "outcome": c.outcome, "detail": c.detail, "units": len(c.units)}
        for c in changes.files
    ]
    changed = {c.path for c in changes.files}  # files the diff edits are never predictions
    units = changes.units
    out["changed_units"] = [
        {"key": u.key, "file": u.file, "kind": u.kind, "qualname": u.qualname,
         "lines_changed": u.lines_changed}
        for u in units
    ]
    if not units:
        out["notes"].append("no changed Python code could be mapped, so nothing was predicted")
    elif spec.graph:
        with clock("graph"):
            _graph_prediction(out, changes, repo, changed, rules)
    else:
        with clock("retrieval"):
            _retrieval_prediction(out, spec, units, repo, changed, rules)
    out["timing"] = clock.totals()
    return out