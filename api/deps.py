"""Small helpers shared by the routes."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import Path as PathParam
from fastapi import Request

from api.errors import BadRequest, NotFound
from api.registry import RepoEntry
from api.security import resolve_inside
from api.state import AppState
from core.repo.loader import RepoLoadError, validate_folder

RepoId = Annotated[str, PathParam(pattern=r"^[0-9a-f]{10}$", description="repository id")]


def get_state(request: Request) -> AppState:
    return request.app.state.api


def entry_or_404(state: AppState, repo_id: str) -> RepoEntry:
    entry = state.registry.get(repo_id)
    if entry is None:
        raise NotFound(f"There is no repository with id {repo_id}.", code="repo_not_found")
    return entry


def checked_repo_path(state: AppState, raw: str) -> Path:
    """An allowed, existing folder, or a 403/400 error."""
    resolved = resolve_inside(raw, state.settings.allowed_roots)
    try:
        return Path(validate_folder(str(resolved)))
    except RepoLoadError as exc:
        raise BadRequest(str(exc), code="invalid_repository") from exc