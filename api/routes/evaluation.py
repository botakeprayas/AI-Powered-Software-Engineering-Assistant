"""Evaluation: validate a benchmark, list runs, read analysis and report. READ ONLY.
Launching a run stays on the command line (it takes hours and locks the test split)."""

import json
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi import Path as PathParam
from fastapi.responses import PlainTextResponse

from api.deps import checked_repo_path, get_state
from api.errors import ApiError, Conflict, NotFound
from api.schemas_analysis import (
    BenchmarkValidateRequest,
    BenchmarkValidateResponse,
    ProblemOut,
    RunDetail,
    RunListItem,
)
from api.security import require_api_key, resolve_inside
from api.state import AppState
from core.experiments.benchmark import (
    check_against_repos,
    check_balance,
    check_labels,
    load_benchmark,
    summarize,
)

router = APIRouter(prefix="/v1/eval", tags=["evaluation"], dependencies=[Depends(require_api_key)])
RunId = Annotated[str, PathParam(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")]
TAIL_BYTES = 8192
ANALYSIS_KEYS = ("run", "warnings", "summary", "comparisons", "cost", "resources", "index",
                 "testexec", "audit")


def read_header(log: Path) -> dict | None:
    try:
        with open(log, encoding="utf-8") as handle:
            data = json.loads(handle.readline())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("type") == "header" else None


def has_footer(log: Path) -> bool:
    try:
        size = log.stat().st_size
        with open(log, "rb") as handle:
            handle.seek(max(0, size - TAIL_BYTES))
            return b'"type": "footer"' in handle.read()
    except OSError:
        return False


def run_dir_of(state: AppState, run_id: str) -> Path:
    base = state.settings.results_dir
    target = resolve_inside(str(base / run_id), [base])
    if not (target / "run.jsonl").is_file():
        raise NotFound(f"There is no run {run_id!r}.", code="run_not_found")
    return target


@router.get("/benchmarks", response_model=list[str])
def list_benchmarks(state: AppState = Depends(get_state)) -> list[str]:
    folder = state.settings.benchmark_dir
    return sorted(p.name for p in folder.glob("*.json")) if folder.is_dir() else []


@router.post("/benchmarks/validate", response_model=BenchmarkValidateResponse)
def validate_benchmark(
    body: BenchmarkValidateRequest, state: AppState = Depends(get_state)
) -> BenchmarkValidateResponse:
    """The same checks as scripts/bench_validate.py. Repository paths must be inside the
    allowed folders."""
    folder = state.settings.benchmark_dir
    path = resolve_inside(str(folder / body.benchmark), [folder])
    if not path.is_file():
        raise NotFound(f"There is no benchmark {body.benchmark!r}.", code="benchmark_not_found")
    roots = {name: checked_repo_path(state, raw) for name, raw in body.repos.items()}
    result = load_benchmark(path)
    problems = list(result.problems)
    benchmark = result.benchmark
    if benchmark is not None:
        problems += check_labels(benchmark, body.strict) + check_balance(benchmark)
        if roots:
            problems += check_against_repos(benchmark, roots, path.parent)
    errors = sum(1 for p in problems if p.severity == "error")
    shown = [
        ProblemOut(severity=p.severity, where=p.where, message=p.message) for p in problems
    ]
    return BenchmarkValidateResponse(
        ok=benchmark is not None and errors == 0, errors=errors, warnings=len(problems) - errors,
        problems=shown,
        summary=summarize(benchmark) if benchmark is not None else None,
        digests=dict(benchmark.digests) if benchmark is not None else {},
        repository_check_done=bool(roots),
    )


@router.get("/runs", response_model=list[RunListItem])
def list_runs(state: AppState = Depends(get_state)) -> list[RunListItem]:
    base = state.settings.results_dir
    if not base.is_dir():
        return []
    found = []
    for folder in sorted(base.iterdir(), reverse=True):
        log = folder / "run.jsonl"
        header = read_header(log) if log.is_file() else None
        if header is None:
            continue
        found.append(RunListItem(
            run_id=folder.name, started_at=header.get("started_at"), mock=header.get("mock"),
            systems=list(header.get("systems", [])), items=len(header.get("items", [])),
            labels_verified=header.get("labels_verified"), finished=has_footer(log),
            analyzed=(folder / "analysis.json").is_file(),
            has_report=(folder / "report" / "report.md").is_file(),
        ))
    return found


@router.get("/runs/{run_id}", response_model=RunDetail)
def get_run(
    run_id: RunId, include_per_item: bool = Query(False), state: AppState = Depends(get_state)
) -> RunDetail:
    """The analysis of a run (metrics with intervals, comparisons, warnings). Run
    `scripts/exp_analyze.py metrics` first."""
    folder = run_dir_of(state, run_id)
    path = folder / "analysis.json"
    if not path.is_file():
        raise Conflict(
            "This run has not been analyzed yet (scripts/exp_analyze.py metrics).",
            code="not_analyzed",
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ApiError("analysis.json could not be read.", code="analysis_unreadable",
                       status_code=500) from exc
    analysis = {key: data.get(key) for key in ANALYSIS_KEYS}
    if include_per_item:
        analysis["per_item"] = data.get("per_item")
    return RunDetail(run_id=run_id, analysis=analysis)


@router.get("/runs/{run_id}/report", response_class=PlainTextResponse)
def get_report(run_id: RunId, state: AppState = Depends(get_state)) -> PlainTextResponse:
    folder = run_dir_of(state, run_id)
    path = folder / "report" / "report.md"
    if not path.is_file():
        raise NotFound("This run has no report yet (scripts/exp_report.py).",
                       code="report_not_found")
    return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/markdown")