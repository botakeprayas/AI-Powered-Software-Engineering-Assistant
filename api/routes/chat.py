"""Chat: version-tagged, validated answers, and the answer history."""

import dataclasses
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi import Path as PathParam

from api.deps import RepoId, entry_or_404, get_state
from api.errors import Conflict, Forbidden, NotFound, Unavailable
from api.loaders import config_errors
from api.schemas_analysis import (
    AnswerDetail,
    AnswerSummary,
    ChatRequest,
    ChatResponse,
    VersionStampOut,
)
from api.security import require_api_key
from api.state import AppState
from core.chat.config import load_qa_config
from core.chat.models import STATUS_ERROR
from core.chat.render import answer_to_markdown
from core.memory.answers import AnswerRecord, VersionStamp, answer_to_dict
from core.memory.render import record_markdown
from core.validation.config import load_validation_config
from services.embedding_service import EmbeddingError

logger = logging.getLogger("api.chat")
router = APIRouter(prefix="/v1/repos", tags=["chat"], dependencies=[Depends(require_api_key)])
AnswerId = Annotated[int, PathParam(ge=1)]


def stamp_out(stamp: VersionStamp) -> VersionStampOut:
    return VersionStampOut(**stamp.to_dict())


def validation_dict(report) -> dict | None:
    if report is None:
        return None
    return {
        "level": report.policy.level if report.policy else None,
        "counts": {str(k): v for k, v in dict(report.counts()).items()},
        "claims": [
            {"label": c.label, "kind": c.kind, "final": c.final, "basis": c.basis,
             "reasons": list(c.reasons)}
            for c in report.claims
        ],
        "notes": list(report.notes),
    }


def summary_of(record: AnswerRecord) -> dict:
    return {
        "id": record.id, "asked_at": record.asked_at, "question": record.question,
        "status": record.status, "version_label": record.version.label,
        "commit": record.version.commit_hash, "freshness": record.freshness,
        "level": record.level, "llm": record.llm, "outdated": record.outdated,
    }


@router.post("/{repo_id}/chat", response_model=ChatResponse)
def chat(repo_id: RepoId, body: ChatRequest, state: AppState = Depends(get_state)) -> ChatResponse:
    """Answer a question about the INDEXED version. Every answer and citation records the
    version it came from. The repository is locked while the model works."""
    if body.mock and not state.settings.allow_mock:
        raise Forbidden(
            "The mock provider is disabled on this server (API_ALLOW_MOCK).",
            code="mock_not_allowed",
        )
    entry = entry_or_404(state, repo_id)
    with config_errors():
        llm = state.llm_factory("mock" if body.mock else None)
        qa_config = load_qa_config()
        validation = dataclasses.replace(load_validation_config(), judge_enabled=body.judge)
    with state.repo(entry) as service:
        if service.store.current_version() is None:
            raise Conflict(
                "This repository has not been indexed yet (POST /v1/repos).", code="not_indexed"
            )
        if service.embedder is None:
            service.embedder = state.embedder()
        try:
            result = service.ask(
                body.question, llm, qa_config=qa_config, validation_config=validation,
                policy=body.policy, reuse=body.reuse,
            )
        except EmbeddingError as exc:
            raise Unavailable(
                f"The question could not be embedded: {exc}", code="embedding_unavailable"
            ) from exc
    if result.blocked:
        status = result.freshness.status if result.freshness else None
        raise Conflict(result.reason, code="answer_blocked", details={"freshness": status})
    fresh = result.validated
    if fresh is not None and fresh.answer.status == STATUS_ERROR:
        message = fresh.answer.message or "The language model failed."
        raise Unavailable(message, code="llm_error")
    if result.cached is not None:
        answer = result.cached.answer
        markdown = record_markdown(result.cached)
        status = result.cached.status
        level, report = result.cached.level, None
    else:
        answer = answer_to_dict(fresh.answer)
        markdown = answer_to_markdown(fresh.answer)
        status, report = fresh.answer.status, fresh.report
        level = report.policy.level if report is not None and report.policy else None
    logger.info(
        "answered repo=%s status=%s version=%s cached=%s",
        entry.id, status, result.stamp.label if result.stamp else "-", result.cached is not None,
    )
    return ChatResponse(
        repo_id=entry.id, question=body.question, status=status, answer=answer,
        markdown=markdown, from_history=result.cached is not None, history_id=result.record_id,
        version=stamp_out(result.stamp) if result.stamp else None,
        freshness=result.freshness.status if result.freshness else None,
        freshness_before=result.freshness_before.status if result.freshness_before else None,
        evidence_level=level, validation=validation_dict(report), citations=result.citations,
        warnings=list(result.warnings),
        index_update=result.refreshed.describe() if result.refreshed else None,
        mock=bool(llm.is_mock),
    )


@router.get("/{repo_id}/answers", response_model=list[AnswerSummary])
def list_answers(
    repo_id: RepoId, limit: int = Query(20, ge=1, le=200), state: AppState = Depends(get_state)
) -> list[AnswerSummary]:
    """Stored answers, newest first. Outdated ones stay visible for audit."""
    entry = entry_or_404(state, repo_id)
    with state.repo(entry) as service:
        records = service.history(limit)
    return [AnswerSummary(**summary_of(r)) for r in records]


@router.get("/{repo_id}/answers/{answer_id}", response_model=AnswerDetail)
def get_answer(
    repo_id: RepoId, answer_id: AnswerId, state: AppState = Depends(get_state)
) -> AnswerDetail:
    """One stored answer with the version, citations and (if any) why it is outdated."""
    entry = entry_or_404(state, repo_id)
    with state.repo(entry) as service:
        record = service.answers.get(answer_id)
    if record is None:
        raise NotFound(f"There is no stored answer #{answer_id}.", code="answer_not_found")
    return AnswerDetail(
        **summary_of(record), version=stamp_out(record.version),
        outdated_reason=record.outdated_reason, answer=record.answer,
        citations=record.citations, markdown=record_markdown(record),
    )