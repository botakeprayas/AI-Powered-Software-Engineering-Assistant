"""Load a run folder written by core.experiments.runner."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from core.experiments.benchmark import Benchmark, Item, load_benchmark
from core.experiments.runner import read_run


class RunLoadError(Exception):
    """The run folder cannot be read, phrased for the user."""


@dataclass
class RunData:
    run_dir: Path
    header: dict
    benchmark: Benchmark
    repo_index: list[dict]
    answers: list[dict]
    impacts: list[dict]
    footer: dict | None
    warnings: list[str] = field(default_factory=list)

    @property
    def items(self) -> dict[str, Item]:
        return {item.id: item for item in self.benchmark.items}

    @property
    def systems(self) -> list[str]:
        return list(self.header.get("systems", []))


def load_run(run_dir: str | Path) -> RunData:
    run_dir = Path(run_dir)
    log = run_dir / "run.jsonl"
    if not log.is_file():
        raise RunLoadError(f"{log} was not found")
    header, rows = read_run(log)
    if header is None:
        raise RunLoadError("the run log has no header")
    parsed = load_benchmark(run_dir / "benchmark.json")
    if parsed.benchmark is None:
        detail = "; ".join(str(p) for p in parsed.errors[:3])
        raise RunLoadError(f"the benchmark copy in the run folder is not valid: {detail}")
    warnings: list[str] = []
    seen: dict[tuple, dict] = {}
    repo_index: list[dict] = []
    footer = None
    for row in rows:
        kind = row.get("type")
        if kind in ("answer", "impact"):
            key = (kind, row["item"], row["system"], row["repeat"])
            if key in seen:
                warnings.append(f"duplicate record for {key[1:]}; the last one is used")
            seen[key] = row
        elif kind == "repo_index":
            repo_index.append(row)
        elif kind == "footer":
            footer = row
    if footer is None:
        warnings.append(
            "the run has no footer: it did not finish (resume it, or treat it as partial)"
        )
    answers = [row for key, row in seen.items() if key[0] == "answer"]
    impacts = [row for key, row in seen.items() if key[0] == "impact"]
    return RunData(
        run_dir, header, parsed.benchmark, repo_index, answers, impacts, footer, warnings
    )


def benchmark_matches(header: dict, benchmark_path: str | Path) -> bool:
    """Is this the very benchmark file the run was made with?"""
    try:
        digest = hashlib.sha256(Path(benchmark_path).read_bytes()).hexdigest()
    except OSError:
        return False
    return digest == (header.get("benchmark") or {}).get("file_sha256")