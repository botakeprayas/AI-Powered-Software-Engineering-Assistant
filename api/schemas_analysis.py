"""Pydantic models for chat, graph, impact and evaluation (Phase 10, part 2)."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from api.schemas import Request, VersionOut

# ---- chat ---------------------------------------------------------------------------


class ChatRequest(Request):
    question: str = Field(min_length=3, max_length=4000)
    policy: Literal["update", "warn", "block"] | None = None
    judge: bool = True
    reuse: bool = False
    mock: bool = False


class VersionStampOut(BaseModel):
    version_id: int
    commit: str | None
    dirty: bool
    tree_digest: str
    label: str
    indexed_at: str
    branch: str | None


class ChatResponse(BaseModel):
    repo_id: str
    question: str
    status: str
    answer: dict[str, Any]
    markdown: str
    from_history: bool
    history_id: int | None
    version: VersionStampOut | None
    freshness: str | None
    freshness_before: str | None
    evidence_level: str | None
    validation: dict[str, Any] | None
    citations: list[dict[str, Any]]
    warnings: list[str]
    index_update: str | None
    mock: bool


class AnswerSummary(BaseModel):
    id: int
    asked_at: str
    question: str
    status: str
    version_label: str
    commit: str | None
    freshness: str
    level: str | None
    llm: str
    outdated: bool


class AnswerDetail(AnswerSummary):
    version: VersionStampOut
    outdated_reason: str
    answer: dict[str, Any]
    citations: list[dict[str, Any]]
    markdown: str


# ---- graph --------------------------------------------------------------------------


class GraphSummary(BaseModel):
    version: VersionOut
    files_analyzed: int
    files_skipped: int
    nodes: dict[str, int]
    edges: dict[str, int]
    ignored: dict[str, int]


class SymbolOut(BaseModel):
    key: str
    file: str
    kind: str
    qualname: str
    start_line: int
    end_line: int


class SymbolList(BaseModel):
    total: int
    truncated: bool
    symbols: list[SymbolOut]


class RelationOut(BaseModel):
    kind: str
    certainty: str
    source: str
    source_label: str
    target: str
    target_label: str
    file: str
    line: int
    reason: str
    candidates: list[str]


class NeighborsOut(BaseModel):
    symbol: SymbolOut
    callers: list[RelationOut]
    callees: list[RelationOut]
    possible_callers: list[RelationOut]
    note: str


class DependentOut(BaseModel):
    label: str
    file: str
    kind: str
    depth: int
    status: str
    why: str


class DependentsOut(BaseModel):
    symbol: SymbolOut
    known: list[DependentOut]
    inferred: list[DependentOut]
    known_tests: list[DependentOut]
    inferred_tests: list[DependentOut]
    truncated: bool
    notes: list[str]
    note: str


# ---- change impact ------------------------------------------------------------------


class ImpactRequest(Request):
    diff: str = Field(min_length=1, max_length=400_000)
    base: Literal["auto", "old", "new"] = "auto"
    use_git: bool = True
    use_ruff: bool = True
    max_depth: int = Field(default=4, ge=1, le=5)


class ImpactUnitOut(BaseModel):
    summary: dict[str, Any]
    what_changed: str
    factors: list[dict[str, Any]]
    known: list[dict[str, Any]]
    inferred: list[dict[str, Any]]
    findings: list[dict[str, Any]]
    notes: list[str]


class ImpactResponse(BaseModel):
    repo_id: str
    version: VersionOut
    freshness: str
    heuristic: bool
    disclaimer: str
    changed_files: list[str]
    units: list[ImpactUnitOut]
    affected_known: list[dict[str, Any]]
    affected_inferred: list[dict[str, Any]]
    tests: list[dict[str, Any]]
    test_command: str
    skipped: list[dict[str, Any]]
    notes: list[str]
    limitations: list[str]


# ---- evaluation (read-only) ---------------------------------------------------------


class BenchmarkValidateRequest(Request):
    benchmark: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}\.json$")
    repos: dict[str, str] = Field(default_factory=dict, max_length=20)
    strict: bool = False


class ProblemOut(BaseModel):
    severity: str
    where: str
    message: str


class BenchmarkValidateResponse(BaseModel):
    ok: bool
    errors: int
    warnings: int
    problems: list[ProblemOut]
    summary: dict[str, Any] | None
    digests: dict[str, str]
    repository_check_done: bool


class RunListItem(BaseModel):
    run_id: str
    started_at: str | None
    mock: bool | None
    systems: list[str]
    items: int
    labels_verified: bool | None
    finished: bool
    analyzed: bool
    has_report: bool


class RunDetail(BaseModel):
    run_id: str
    analysis: dict[str, Any]