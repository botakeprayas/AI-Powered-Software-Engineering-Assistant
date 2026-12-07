"""Pydantic models: what the API accepts and returns. Requests reject unknown fields, so a
typo in a field name is an error instead of being silently ignored."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str
    details: object | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class VersionOut(BaseModel):
    id: int
    label: str
    commit: str | None
    dirty: bool
    branch: str | None
    indexed_at: str
    file_count: int
    symbol_count: int


class RepoOut(BaseModel):
    id: str
    path: str
    name: str
    added_at: str
    indexed_at: str | None
    version_label: str | None


class ChangesOut(BaseModel):
    counts: dict[str, int]
    added: list[str]
    modified: list[str]
    deleted: list[str]
    renamed: list[dict[str, str]]
    truncated: bool


class IngestRequest(Request):
    path: str = Field(min_length=1, max_length=1024, description="a folder under an allowed root")
    force_full: bool = False

    @field_validator("path")
    @classmethod
    def no_control_characters(cls, value: str) -> str:
        if any(ord(ch) < 32 for ch in value):
            raise ValueError("path must not contain control characters")
        return value


class IngestResult(BaseModel):
    repo: RepoOut
    version: VersionOut
    created_version: bool
    first_index: bool
    changes: ChangesOut
    files_extracted: int
    symbols_extracted: int
    symbols_total: int
    graph_mode: str
    graph_reason: str
    embedded: int | None
    reused: int | None
    removed: int | None
    vectors_ready: bool
    seconds: float
    notes: list[str]
    warnings: list[str]


class FreshnessOut(BaseModel):
    status: str
    headline: str
    reasons: list[str]
    indexed_version: VersionOut | None
    head: str | None
    dirty: bool
    changes: ChangesOut | None


class SearchRequest(Request):
    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["keyword", "semantic", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    include_code: bool = False
    check_freshness: bool = True


class SearchHit(BaseModel):
    rank: int
    key: str
    file: str
    start_line: int
    end_line: int
    kind: str
    qualname: str
    semantic_score: float | None
    keyword_rank: int | None
    keyword_score: float | None
    code: str | None = None


class SearchResponse(BaseModel):
    repo_id: str
    query: str
    mode: str
    version: VersionOut
    freshness: str | None
    warnings: list[str]
    hits: list[SearchHit]


class InfoOut(BaseModel):
    api_version: str
    auth_required: bool
    allowed_roots: list[str]
    embedding_model: str
    embedding_loaded: bool
    llm_provider: str | None
    llm_model: str | None
    mock_allowed: bool