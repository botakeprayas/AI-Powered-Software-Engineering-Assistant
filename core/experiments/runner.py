"""Run the systems on identical questions with identical rules and log every raw output.

A run is a folder with run.jsonl (header, repo_index, answer and impact records, footer),
a copy of the benchmark file and the vector cache. Runs can be resumed (same fingerprint), and
the test split is locked: it needs the digest you recorded beforehand and runs once.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from core.experiments.benchmark import ERROR, IMPACT, Benchmark, Item, check_against_repos
from core.experiments.config import Rules, collect_environment, fingerprint
from core.experiments.llm import MeteredLLM
from core.experiments.repos import RepoContext, build_repo_context
from core.experiments.systems import REQUIRED, SYSTEMS, answer_item, impact_item, question_text
from services.embedding_service import EmbeddingService
from services.llm_service import LLMService

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEDGER = "test_split_ledger.json"


class RunRefused(Exception):
    """The run was not started, for the listed reasons."""

    def __init__(self, reasons: list[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = list(reasons)


class RunConfigMismatch(Exception):
    """A resumed run does not match the configuration it was started with."""


@dataclass(frozen=True)
class RunPlan:
    benchmark: Benchmark
    benchmark_path: Path
    repo_roots: dict[str, Path]
    systems: tuple[str, ...] = REQUIRED
    split: str | None = None
    categories: tuple[str, ...] = ()
    item_ids: tuple[str, ...] = ()
    limit: int | None = None
    rules: Rules = field(default_factory=Rules)
    allow_unverified: bool = False  # development only; never applies to the test split
    expect_test_digest: str = ""
    allow_repeat_test: bool = False


@dataclass
class RunSummary:
    run_dir: Path
    fingerprint: str
    written: int = 0
    skipped: int = 0
    llm_errors: int = 0
    internal_errors: int = 0


def selected_items(plan: RunPlan) -> list[Item]:
    items = sorted(plan.benchmark.items, key=lambda i: i.id)
    if plan.split:
        items = [i for i in items if i.split == plan.split]
    if plan.categories:
        items = [i for i in items if i.category in plan.categories]
    if plan.item_ids:
        wanted = set(plan.item_ids)
        items = [i for i in items if i.id in wanted]
    return items[: plan.limit] if plan.limit is not None else items


def read_ledger(out_root: Path) -> dict[str, list[str]]:
    try:
        data = json.loads((Path(out_root) / LEDGER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _record_in_ledger(out_root: Path, digest: str, run_id: str) -> None:
    ledger = read_ledger(out_root)
    ledger.setdefault(digest, []).append(run_id)
    (Path(out_root) / LEDGER).write_text(json.dumps(ledger, indent=2), encoding="utf-8")


def check_plan(
    plan: RunPlan, items: list[Item], out_root: Path, resume_id: str = "", mock: bool = False
) -> list[str]:
    """Reasons to refuse the run (empty list: go ahead)."""
    reasons: list[str] = []
    unknown = [s for s in plan.systems if s not in SYSTEMS]
    if unknown:
        reasons.append(f"unknown system(s): {', '.join(unknown)}")
    if not plan.systems:
        reasons.append("no systems were chosen")
    if not items:
        reasons.append("no questions were selected")
    for repo_id in sorted({i.repo for i in items}):
        if repo_id not in plan.repo_roots:
            reasons.append(f"repository {repo_id} has no folder (use --repo {repo_id}=PATH)")
    if reasons:
        return reasons
    problems = check_against_repos(plan.benchmark, plan.repo_roots, plan.benchmark_path.parent)
    reasons += [str(p) for p in problems if p.severity == ERROR]
    for item in items:
        if item.label.verified and item.label.blind_to_system_output:
            continue
        if item.split == "dev" and plan.allow_unverified:
            continue
        why = (
            "is not verified by a human" if not item.label.verified
            else "was labeled after seeing system output"
        )
        reasons.append(f"item {item.id} ({item.split} split): the gold answer {why}")
    if any(i.split == "test" for i in items):
        digest = plan.benchmark.digests.get("test", "")
        if not plan.expect_test_digest:
            reasons.append(
                "the test split is locked: pass --expect-test-digest with the digest you "
                "recorded in PREREGISTRATION.md"
            )
        elif plan.expect_test_digest != digest:
            reasons.append("the test split changed since you recorded its digest")
        if not mock and not plan.allow_repeat_test:
            earlier = [r for r in read_ledger(out_root).get(digest, []) if r != resume_id]
            if earlier:
                reasons.append(
                    "the test split with this digest has already been run "
                    f"({', '.join(earlier)}); it is run once"
                )
    return reasons


def plan_lines(plan: RunPlan, items: list[Item]) -> list[str]:
    cats = sorted({i.category for i in items})
    return [
        f"Systems: {', '.join(plan.systems)}",
        f"Items selected: {len(items)} ({', '.join(cats) or 'none'})",
        "Rules: " + ", ".join(f"{k}={v}" for k, v in plan.rules.to_dict().items()),
    ]


class JsonlWriter:
    def __init__(self, path: Path) -> None:
        path = Path(path)
        size = path.stat().st_size if path.exists() else 0
        needs_newline = size > 0 and path.read_bytes()[-1:] != b"\n"
        self._handle = open(path, "a", encoding="utf-8", newline="\n")  # noqa: SIM115
        if needs_newline:  # a crash can leave half a line; never glue a new record to it
            self._handle.write("\n")

    def write(self, record: dict) -> None:
        self._handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def read_run(path: Path) -> tuple[dict | None, list[dict]]:
    """(header, other records). A half-written last line is ignored."""
    header = None
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if data.get("type") == "header" and header is None:
            header = data
        else:
            rows.append(data)
    return header, rows


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fingerprint_parts(plan, items, llm, embedder) -> dict:
    used = {i.repo for i in items}
    return {
        "rules": plan.rules.to_dict(), "systems": list(plan.systems),
        "items": [i.id for i in items], "benchmark": plan.benchmark.name,
        "digests": plan.benchmark.digests,
        "repos": {
            r.id: {"commit": r.commit, "tree_digest": r.tree_digest}
            for r in plan.benchmark.repos if r.id in used
        },
        "llm": {"provider": llm.provider, "model": llm.model_name, "mock": llm.is_mock},
        "embedding_model": embedder.model_name,
    }


def run_experiment(
    plan: RunPlan,
    llm: LLMService,
    embedder: EmbeddingService,
    out_root: Path,
    resume: Path | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> RunSummary:
    out_root = Path(out_root)
    items = selected_items(plan)
    metered = llm if isinstance(llm, MeteredLLM) else MeteredLLM(llm)
    parts = _fingerprint_parts(plan, items, metered, embedder)
    fp = fingerprint(parts)
    resume_name = Path(resume).name if resume else ""
    reasons = check_plan(plan, items, out_root, resume_name, metered.is_mock)
    if reasons:
        raise RunRefused(reasons)
    done: set[tuple] = set()
    if resume:
        run_dir = Path(resume)
        log = run_dir / "run.jsonl"
        header, old = read_run(log) if log.exists() else (None, [])
        if header is None:
            raise RunRefused([f"{run_dir} is not a run folder (no header found)"])
        if header.get("fingerprint") != fp:
            raise RunConfigMismatch(
                "the configuration differs from the run being resumed (rules, systems, items, "
                "repositories, benchmark or models changed)"
            )
        done = {
            (r["type"], r["item"], r["system"], r["repeat"])
            for r in old if r.get("type") in ("answer", "impact")
        }
        run_id = header["run_id"]
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")[:-3]
        run_id = f"{stamp}-{fp[:8]}"
        run_dir = out_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(plan.benchmark_path, run_dir / "benchmark.json")
        if any(i.split == "test" for i in items) and not metered.is_mock:
            _record_in_ledger(out_root, plan.benchmark.digests.get("test", ""), run_id)
    writer = JsonlWriter(run_dir / "run.jsonl")
    summary = RunSummary(run_dir, fp)
    contexts: dict[str, RepoContext] = {}
    try:
        if not resume:
            writer.write(_header(plan, items, metered, embedder, run_id, fp))
        base_dir = plan.benchmark_path.parent
        for repo_id in sorted({i.repo for i in items}):
            ctx = build_repo_context(repo_id, plan.repo_roots[repo_id], embedder, run_dir / "work")
            contexts[repo_id] = ctx
            writer.write({
                "type": "repo_index", "run_id": run_id, "repo": repo_id,
                "symbols": ctx.symbol_count, "index_seconds": ctx.index_seconds,
                "embedded": ctx.embedded, "reused": ctx.reused, "resumed": bool(resume),
            })
        total = len(items) * len(plan.systems) * plan.rules.repeats
        step = 0
        for repeat in range(plan.rules.repeats):
            for item in items:
                kind = "impact" if item.category == IMPACT else "answer"
                text = question_text(item, base_dir, plan.rules)
                for name in plan.systems:
                    step += 1
                    if (kind, item.id, name, repeat) in done:
                        summary.skipped += 1
                        continue
                    record = _one(
                        kind, name, item, text, contexts[item.repo], plan, metered,
                        base_dir, summary,
                    )
                    record.update({
                        "type": kind, "run_id": run_id, "item": item.id, "system": name,
                        "repeat": repeat, "category": item.category, "split": item.split,
                        "repo": item.repo, "phrasing": item.phrasing,
                        "question_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "timestamp": _now(),
                    })
                    writer.write(record)
                    summary.written += 1
                    if progress:
                        progress(step, total, f"{item.id} {name}")
        writer.write({
            "type": "footer", "run_id": run_id, "finished_at": _now(), "written": summary.written,
            "skipped": summary.skipped, "llm_errors": summary.llm_errors,
            "internal_errors": summary.internal_errors,
        })
    finally:
        for ctx in contexts.values():
            ctx.close()
        writer.close()
    return summary


def _one(kind, name, item, text, repo, plan, llm, base_dir, summary) -> dict:
    spec = SYSTEMS[name]
    try:
        if kind == "answer":
            record = answer_item(spec, item, text, repo, plan.rules, llm)
        else:
            diff = (base_dir / item.impact.diff_file).read_text(encoding="utf-8-sig")
            record = impact_item(spec, item, diff, repo, plan.rules)
    except Exception as exc:  # noqa: BLE001 - one broken record must not lose a long run
        llm.drain()
        record = {
            "status": "error", "internal_error": True, "abstained": False,
            "error": f"internal error: {type(exc).__name__}: {exc}",
        }
        summary.internal_errors += 1
        return record
    if kind == "answer" and record["status"] == "error":
        summary.llm_errors += 1
    return record


def _header(plan, items, llm, embedder, run_id, fp) -> dict:
    sha = hashlib.sha256(plan.benchmark_path.read_bytes()).hexdigest()
    used = {i.repo for i in items}
    return {
        "type": "header", "run_id": run_id, "fingerprint": fp, "started_at": _now(),
        "mock": llm.is_mock, "rules": plan.rules.to_dict(), "systems": list(plan.systems),
        "system_descriptions": {n: SYSTEMS[n].description for n in plan.systems},
        "items": [i.id for i in items],
        "benchmark": {"name": plan.benchmark.name, "version": plan.benchmark.version,
                      "digests": plan.benchmark.digests, "file_sha256": sha},
        "repos": {
            r.id: {"commit": r.commit, "tree_digest": r.tree_digest, "source": r.source,
                   "own_project": r.own_project}
            for r in plan.benchmark.repos if r.id in used
        },
        "labels_verified": all(
            i.label.verified and i.label.blind_to_system_output for i in items
        ),
        "embedding_model": embedder.model_name,
        "environment": collect_environment(PROJECT_ROOT, llm, embedder.model_name),
    }