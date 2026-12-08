"""Change-impact analysis for a pasted diff. Ranks are HEURISTIC, never probabilities."""

import dataclasses
import logging

from fastapi import APIRouter, Depends

from api.convert import version_out
from api.deps import RepoId, entry_or_404, get_state
from api.errors import Conflict
from api.loaders import config_errors, stored_context
from api.schemas_analysis import ImpactRequest, ImpactResponse, ImpactUnitOut
from api.security import require_api_key
from api.state import AppState
from core.impact.analyze import analyze_impact, default_signals, load_impact_config
from core.impact.changes import IndexView, map_diff
from core.impact.diff_parser import parse_diff
from core.impact.render import (
    dependent_rows,
    factor_rows,
    file_rows,
    recommended_rows,
    skipped_rows,
    unit_rows,
)
from core.memory.freshness import STALE

logger = logging.getLogger("api.impact")
router = APIRouter(prefix="/v1/repos", tags=["impact"], dependencies=[Depends(require_api_key)])


def finding_rows(item) -> list[dict]:
    return [{"code": f.code, "line": f.line, "message": f.message} for f in item.findings]


@router.post("/{repo_id}/impact", response_model=ImpactResponse)
def impact(
    repo_id: RepoId, body: ImpactRequest, state: AppState = Depends(get_state)
) -> ImpactResponse:
    """Which functions, files and tests may a diff affect? Known (confirmed) and inferred
    (uncertain) impacts are returned separately."""
    entry = entry_or_404(state, repo_id)
    with config_errors():
        base = load_impact_config()
        config = dataclasses.replace(
            base, use_git=base.use_git and body.use_git, use_ruff=base.use_ruff and body.use_ruff,
            traversal=dataclasses.replace(base.traversal, max_depth=body.max_depth),
        )
    with state.repo(entry) as service:
        context, version = stored_context(state, entry)
        fresh = service.freshness()
    if fresh.status == STALE:
        first = fresh.reasons[0] if fresh.reasons else ""
        raise Conflict(
            "The index is stale, so the diff cannot be mapped to symbols reliably. "
            f"Index the repository again. {first}".strip(),
            code="index_stale", details={"freshness": fresh.status},
        )
    view = IndexView.from_context(context)
    changes = map_diff(parse_diff(body.diff), view, body.base)
    report = analyze_impact(changes, context, view, config, default_signals(context.root, config))
    logger.info(
        "impact repo=%s units=%d known_files=%d inferred_files=%d",
        entry.id, len(report.units), len(report.affected_known), len(report.affected_inferred),
    )
    units = [
        ImpactUnitOut(
            summary=row, what_changed=item.unit.describe(), factors=factor_rows(item),
            known=dependent_rows(item.known), inferred=dependent_rows(item.inferred),
            findings=finding_rows(item), notes=list(item.notes),
        )
        for row, item in zip(unit_rows(report), report.units, strict=True)
    ]
    return ImpactResponse(
        repo_id=entry.id, version=version_out(version), freshness=fresh.status, heuristic=True,
        disclaimer=report.disclaimer, changed_files=list(report.changed_files), units=units,
        affected_known=file_rows(report.affected_known),
        affected_inferred=file_rows(report.affected_inferred),
        tests=recommended_rows(report.tests), test_command=report.test_command,
        skipped=skipped_rows(report), notes=list(report.notes),
        limitations=list(report.limitations),
    )