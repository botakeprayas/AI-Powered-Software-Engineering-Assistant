"""Small helpers shared by the analysis routes."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from api.errors import ApiError, Conflict
from api.registry import RepoEntry
from api.state import AppState
from core.graph.expand import GraphContext
from core.memory.graphparts import MemoryIndexError
from core.memory.indexer import load_graph_context
from core.memory.models import VersionRecord


@contextmanager
def config_errors() -> Iterator[None]:
    """A bad .env value is a server problem, reported as one (the message is a setting name)."""
    try:
        yield
    except ValueError as exc:
        raise ApiError(
            f"Server configuration problem: {exc}", code="config_error", status_code=500
        ) from exc


def stored_context(state: AppState, entry: RepoEntry) -> tuple[GraphContext, VersionRecord]:
    """The dependency graph and symbols of the indexed version, read from the memory store
    (no file is parsed). 409 if the repository was never indexed or the store is damaged."""
    with state.repo(entry) as service:
        version = service.store.current_version()
        if version is None:
            raise Conflict(
                "This repository has not been indexed yet (POST /v1/repos).",
                code="not_indexed",
            )
        try:
            return load_graph_context(service.store, service.root), version
        except MemoryIndexError as exc:
            raise Conflict(
                f"The stored graph is incomplete ({exc}). Index the repository again.",
                code="index_inconsistent",
            ) from exc