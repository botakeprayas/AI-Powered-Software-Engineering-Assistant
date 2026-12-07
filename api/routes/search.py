"""Keyword, semantic and hybrid search over the indexed version."""

from typing import Annotated

from fastapi import APIRouter, Depends

from api.convert import search_hit, version_out
from api.deps import RepoId, entry_or_404, get_state
from api.errors import Unavailable
from api.schemas import SearchRequest, SearchResponse
from api.security import require_api_key
from api.state import AppState
from core.memory.freshness import BEHIND, STALE
from services.embedding_service import EmbeddingError

router = APIRouter(prefix="/v1/repos", tags=["search"], dependencies=[Depends(require_api_key)])


@router.post("/{repo_id}/search", response_model=SearchResponse)
def search(
    repo_id: RepoId, body: SearchRequest, state: Annotated[AppState, Depends(get_state)]
) -> SearchResponse:
    """Search the INDEXED version. A stale index is reported in `warnings`; it is never
    updated silently."""
    entry = entry_or_404(state, repo_id)
    warnings: list[str] = []
    freshness_status = None
    with state.repo(entry) as service:
        version = state.prepare_search(service)
        if body.check_freshness:
            fresh = service.freshness()
            freshness_status = fresh.status
            if fresh.status == STALE:
                first = fresh.reasons[0] if fresh.reasons else ""
                warnings.append(f"STALE INDEX: {fresh.headline} {first}".strip())
            elif fresh.status == BEHIND:
                warnings.append(fresh.headline)
        try:
            results = service.retrieval_cache.search(body.query, mode=body.mode, top_k=body.top_k)
        except EmbeddingError as exc:
            raise Unavailable(
                f"The query could not be embedded: {exc}", code="embedding_unavailable"
            ) from exc
    hits = [search_hit(rank, hit, body.include_code) for rank, hit in enumerate(results, 1)]
    return SearchResponse(
        repo_id=entry.id, query=body.query, mode=body.mode, version=version_out(version),
        freshness=freshness_status, warnings=warnings, hits=hits,
    )