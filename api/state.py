"""Shared objects of one running API: settings, registry, the embedding model, and one
MemoryService (with a lock) per repository."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from api.errors import Conflict, Unavailable
from api.registry import ApiRegistry, RepoEntry
from api.settings import ApiSettings
from core.memory.models import VersionRecord
from core.memory.service import MemoryService
from services.embedding_service import EmbeddingError, EmbeddingService
from services.llm_service import LLMService


@dataclass
class ManagedRepo:
    service: MemoryService
    lock: threading.RLock = field(default_factory=threading.RLock)


class AppState:
    def __init__(
        self,
        settings: ApiSettings,
        registry: ApiRegistry,
        embedder_factory: Callable[[], EmbeddingService],
        llm_factory: Callable[[str | None], LLMService],
        service_factory: Callable[[Path], MemoryService],
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.llm_factory = llm_factory
        self._embedder_factory = embedder_factory
        self._service_factory = service_factory
        self._embedder: EmbeddingService | None = None
        self._embedder_lock = threading.Lock()
        self._managed: dict[str, ManagedRepo] = {}
        self._managed_lock = threading.Lock()

    @property
    def embedder_loaded(self) -> bool:
        return self._embedder is not None

    def embedder(self) -> EmbeddingService:
        """The embedding model, loaded on first use (loading takes seconds)."""
        with self._embedder_lock:
            if self._embedder is None:
                try:
                    self._embedder = self._embedder_factory()
                except EmbeddingError as exc:
                    raise Unavailable(
                        f"The embedding model could not be loaded: {exc}",
                        code="embedding_unavailable",
                    ) from exc
            return self._embedder

    def _get_managed(self, entry: RepoEntry) -> ManagedRepo:
        with self._managed_lock:
            if entry.id not in self._managed:
                self._managed[entry.id] = ManagedRepo(self._service_factory(Path(entry.path)))
            return self._managed[entry.id]

    @contextmanager
    def repo(self, entry: RepoEntry, wait: float | None = None) -> Iterator[MemoryService]:
        """Use a repository's service while holding its lock. wait=0 refuses at once if it
        is busy; None waits up to API_LOCK_WAIT_SECONDS."""
        managed = self._get_managed(entry)
        timeout = self.settings.lock_wait_seconds if wait is None else wait
        if not managed.lock.acquire(timeout=timeout):
            raise Conflict(
                "The repository is busy with another request. Try again shortly.",
                code="repo_busy",
            )
        try:
            yield managed.service
        finally:
            managed.lock.release()

    def prepare_search(self, service: MemoryService) -> VersionRecord:
        """Make sure vectors exist for the current index version (caller holds the lock)."""
        version = service.store.current_version()
        if version is None:
            raise Conflict(
                "This repository has not been indexed yet (POST /v1/repos).", code="not_indexed"
            )
        if service.embedder is None:
            service.embedder = self.embedder()
        # _ensure_engine is a private Phase 8 method: this is the only place that calls it.
        if not service._ensure_engine(version):
            raise Unavailable(
                f"The vector index is not ready: {service.engine_error}",
                code="vectors_unavailable",
            )
        return version

    def forget(self, repo_id: str) -> None:
        with self._managed_lock:
            managed = self._managed.pop(repo_id, None)
        if managed is not None:
            with managed.lock:
                managed.service.close()

    def close(self) -> None:
        with self._managed_lock:
            managed, self._managed = list(self._managed.values()), {}
        for item in managed:
            item.service.close()
        self.registry.close()