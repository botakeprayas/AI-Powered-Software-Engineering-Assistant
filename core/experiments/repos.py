"""One shared index per repository, so every system searches exactly the same symbols."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

from core.graph.expand import GraphContext, load_graph_context
from core.impact.changes import IndexView
from core.repo.source import ScannedSymbolSource
from core.semantic.engine import CodeSearchEngine
from core.validation.snapshot import IndexSnapshot
from services.embedding_service import EmbeddingService


class IndexMismatch(RuntimeError):
    """The search index and the dependency graph disagree about the repository."""


@dataclass
class RepoContext:
    repo_id: str
    root: Path
    engine: CodeSearchEngine
    graph_context: GraphContext
    view: IndexView
    snapshot: IndexSnapshot
    symbol_count: int
    index_seconds: float
    embedded: int
    reused: int

    def close(self) -> None:
        self.engine.close()


def build_repo_context(
    repo_id: str, root: Path, embedder: EmbeddingService, work_dir: Path
) -> RepoContext:
    """Index a repository once. The vector cache in `work_dir` makes re-runs faster, so
    index time is only comparable between runs when `embedded` is the same."""
    root = Path(root).resolve()
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", repo_id)
    started = time.perf_counter()
    engine = CodeSearchEngine(ScannedSymbolSource(root), embedder, work_dir / f"semantic-{safe}.db")
    try:
        stats = engine.sync()
        graph_context = load_graph_context(root)
        if set(engine.stored_locations()) != set(graph_context.symbols):
            raise IndexMismatch(
                f"the search index and the dependency graph of {repo_id} hold different symbols"
            )
        view = IndexView.from_context(graph_context)
        snapshot = IndexSnapshot.from_engine(root, engine)
    except BaseException:
        engine.close()
        raise
    return RepoContext(
        repo_id, root, engine, graph_context, view, snapshot, stats.total,
        time.perf_counter() - started, stats.embedded, stats.reused,
    )