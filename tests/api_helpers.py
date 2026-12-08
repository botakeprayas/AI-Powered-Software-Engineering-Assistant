"""Helpers for the API tests. HashEmbedder and MockLLM are fakes, not real models."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi.testclient import TestClient
from memory_helpers import copy_sample
from memory_service_helpers import HashEmbedder

from api.app import create_app
from api.registry import ApiRegistry
from api.settings import ApiSettings
from api.state import AppState
from core.memory.service import MemoryService
from core.memory.store import MemoryStore
from services.llm_service import MockLLM

KEY = "k" * 24
TAX_EDIT = ("(1 + TAX_RATE), 2)", "(1 + TAX_RATE), 3)")


@dataclass
class Api:
    client: TestClient
    tmp: Path
    embedder: HashEmbedder
    state: AppState

    def sample_repo(self, name: str = "repo") -> Path:
        return copy_sample(self.tmp / name)

    def ingest(self, root: Path, **extra):
        return self.client.post("/v1/repos", json={"path": str(root), **extra})


@contextmanager
def open_api(tmp_path: Path, api_key: str = "", llm=None, **overrides) -> Iterator[Api]:
    tmp_path.mkdir(parents=True, exist_ok=True)  # callers may pass a folder that does not exist
    (tmp_path / "vec").mkdir(exist_ok=True)
    settings = ApiSettings(
        api_key=api_key, allowed_roots=(tmp_path,), results_dir=tmp_path / "results",
        benchmark_dir=tmp_path / "benchmarks", **overrides,
    )
    embedder = HashEmbedder()
    model = llm if llm is not None else MockLLM()

    def service_factory(root: Path) -> MemoryService:
        vectors = tmp_path / "vec" / f"{root.name}.db"
        return MemoryService(root, embedder=None, store=MemoryStore(), semantic_db=vectors)

    app = create_app(
        settings, registry=ApiRegistry(), embedder_factory=lambda: embedder,
        llm_factory=lambda provider=None: model, service_factory=service_factory,
    )
    with TestClient(app) as client:
        yield Api(client, tmp_path, embedder, app.state.api)