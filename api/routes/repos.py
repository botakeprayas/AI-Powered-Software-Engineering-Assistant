"""Repository registration, indexing, freshness."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Response

from api.convert import freshness_out, ingest_result, repo_out
from api.deps import RepoId, checked_repo_path, entry_or_404, get_state
from api.errors import NotFound
from api.schemas import FreshnessOut, IngestRequest, IngestResult, RepoOut
from api.security import require_api_key
from api.state import AppState

logger = logging.getLogger("api.repos")
router = APIRouter(prefix="/v1/repos", tags=["repositories"],
                   dependencies=[Depends(require_api_key)])


@router.post("", response_model=IngestResult)
def ingest(
    body: IngestRequest, response: Response, state: Annotated[AppState, Depends(get_state)]
) -> IngestResult:
    """Register a folder and index it, or update the index (only changed files are
    reprocessed). This request can take minutes the first time."""
    root = checked_repo_path(state, body.path)
    embedder = state.embedder()  # fail fast, before anything is registered
    entry, created = state.registry.add(root)
    with state.repo(entry, wait=0) as service:
        if service.embedder is None:
            service.embedder = embedder
        update = service.refresh(force_full=body.force_full, note="api ingest")
        vectors_ready = service.retrieval_cache is not None
    state.registry.mark_indexed(entry.id, update.version.label)
    entry = state.registry.get(entry.id)
    logger.info(
        "indexed repo=%s version=%s files_extracted=%d seconds=%.1f",
        entry.id, update.version.label, len(update.files_extracted), update.seconds,
    )
    response.status_code = 201 if created else 200
    return ingest_result(entry, update, vectors_ready)


@router.get("", response_model=list[RepoOut])
def list_repos(state: Annotated[AppState, Depends(get_state)]) -> list[RepoOut]:
    return [repo_out(entry) for entry in state.registry.list()]


@router.get("/{repo_id}", response_model=RepoOut)
def get_repo(repo_id: RepoId, state: Annotated[AppState, Depends(get_state)]) -> RepoOut:
    return repo_out(entry_or_404(state, repo_id))


@router.delete("/{repo_id}", status_code=204)
def delete_repo(repo_id: RepoId, state: Annotated[AppState, Depends(get_state)]) -> Response:
    """Deregister a repository. Its index files stay on disk."""
    entry_or_404(state, repo_id)
    state.forget(repo_id)
    state.registry.remove(repo_id)
    return Response(status_code=204)


@router.get("/{repo_id}/freshness", response_model=FreshnessOut)
def freshness(repo_id: RepoId, state: Annotated[AppState, Depends(get_state)]) -> FreshnessOut:
    """Compare the folder with the indexed version. Reads and hashes files; writes nothing."""
    entry = entry_or_404(state, repo_id)
    with state.repo(entry) as service:
        try:
            result = service.freshness()
        except OSError as exc:
            raise NotFound(
                "The repository folder can no longer be read.", code="repo_folder_missing"
            ) from exc
    return freshness_out(result)