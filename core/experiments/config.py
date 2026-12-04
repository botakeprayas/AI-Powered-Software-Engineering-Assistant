"""Fixed rules and environment capture for the Phase 9 experiments."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

from core.memory.gitrepo import GitRepo

PACKAGES = ("numpy", "faiss-cpu", "sentence-transformers", "networkx", "torch")


@dataclass(frozen=True)
class Rules:
    """Every knob that must be identical for all systems. It is logged with every run."""

    seed: int = 1234
    temperature: float = 0.0
    num_ctx: int = 8192
    max_answer_tokens: int = 800
    evidence_slots: int = 8  # excerpts in the prompt, for EVERY system
    seed_slots: int = 5  # graph systems: hybrid seeds; the other slots are graph neighbours
    max_code_chars: int = 1200
    max_total_chars: int = 9000
    retrieval_depth: int = 10  # length of the ranked list used for Recall@k and MRR
    impact_search_depth: int = 30
    impact_store_cap: int = 50
    graph_depth: int = 1
    graph_per_direction: int = 2
    traceback_chars: int = 1500
    repeats: int = 1
    debug_tests: bool = True
    log_code: bool = True

    def __post_init__(self) -> None:
        checks = (
            (self.temperature >= 0, "temperature must be 0 or more"),
            (self.num_ctx >= 2048, "num_ctx must be at least 2048"),
            (self.max_answer_tokens >= 100, "max_answer_tokens must be at least 100"),
            (self.evidence_slots >= 2, "evidence_slots must be at least 2"),
            (
                1 <= self.seed_slots < self.evidence_slots,
                "seed_slots must be at least 1 and below evidence_slots",
            ),
            (self.max_code_chars >= 20, "max_code_chars must be at least 20"),
            (
                self.max_total_chars >= self.max_code_chars,
                "max_total_chars is below max_code_chars",
            ),
            (
                self.retrieval_depth >= self.evidence_slots,
                "retrieval_depth is below evidence_slots",
            ),
            (self.impact_search_depth >= 5, "impact_search_depth must be at least 5"),
            (self.impact_store_cap >= 10, "impact_store_cap must be at least 10"),
            (1 <= self.graph_depth <= 3, "graph_depth must be between 1 and 3"),
            (self.graph_per_direction >= 1, "graph_per_direction must be at least 1"),
            (self.traceback_chars >= 0, "traceback_chars must be 0 or more"),
            (1 <= self.repeats <= 10, "repeats must be between 1 and 10"),
        )
        for ok, message in checks:
            if not ok:
                raise ValueError(message)

    def to_dict(self) -> dict:
        return asdict(self)


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def fingerprint(parts: dict) -> str:
    """A hash of everything that defines a run. A run can be resumed only if it matches."""
    return hashlib.sha256(canonical(parts).encode("utf-8")).hexdigest()


def package_versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def collect_environment(project_root: Path, llm=None, embedding_model: str = "") -> dict:
    """Facts about the machine, the code and the model server that a reader needs to
    reproduce or judge a run. Missing information is recorded as None, never guessed."""
    git = GitRepo(Path(project_root))
    available = git.available()
    server_info = getattr(llm, "server_info", None)
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": package_versions(),
        "project_commit": git.head() if available else None,
        "project_dirty": git.is_dirty() if available else None,
        "embedding_model": embedding_model,
        "llm": {
            "provider": getattr(llm, "provider", ""),
            "model": getattr(llm, "model_name", ""),
            "is_mock": bool(getattr(llm, "is_mock", False)),
        },
        "ollama": server_info() if callable(server_info) else {},
    }