"""Run the Phase 9 systems on a benchmark (identical questions, rules and LLM settings).

Examples (from the project root):
  python scripts\\exp_run.py --benchmark benchmarks\\bench.json --repo r1=C:\\repos\\foo --dry-run
  python scripts\\exp_run.py --benchmark benchmarks\\bench.json --repo r1=C:\\repos\\foo --split dev
  python scripts\\exp_run.py ... --split test --expect-test-digest <digest>
  python scripts\\exp_run.py ... --resume results\\<run folder>

Exit codes: 0 finished, 4 finished with errors, 3 refused, 2 model problem, 1 bad input.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

from core.experiments.benchmark import SPLITS, load_benchmark  # noqa: E402
from core.experiments.config import Rules  # noqa: E402
from core.experiments.llm import MeasuredOllamaLLM, check_determinism  # noqa: E402
from core.experiments.runner import (  # noqa: E402
    RunConfigMismatch,
    RunPlan,
    RunRefused,
    check_plan,
    plan_lines,
    run_experiment,
    selected_items,
)
from core.experiments.systems import REQUIRED  # noqa: E402
from core.logging_config import setup_logging  # noqa: E402
from core.semantic.config import embedding_model_name  # noqa: E402
from core.settings import DEFAULT_ENV_FILE, load_settings  # noqa: E402
from services.embedding_service import EmbeddingError, SentenceTransformerEmbedder  # noqa: E402
from services.llm_service import (  # noqa: E402
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    LLMError,
    MockLLM,
)

RULE_FLAGS = (
    "seed",
    "repeats",
    "evidence_slots",
    "seed_slots",
    "retrieval_depth",
    "max_total_chars",
)

def make_embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(embedding_model_name())


def make_llm(rules: Rules, mock: bool):
    if mock:
        return MockLLM()
    load_dotenv(DEFAULT_ENV_FILE, override=False)
    return MeasuredOllamaLLM(
        base_url=(os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_URL).strip(),
        model=(os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL).strip(),
        timeout=float(os.getenv("LLM_TIMEOUT_SECONDS") or 120),
        max_retries=int(os.getenv("LLM_MAX_RETRIES") or 2),
        num_ctx=rules.num_ctx,
        seed=rules.seed,
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Phase 9 experiment")
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--repo", action="append", metavar="ID=PATH")
    parser.add_argument("--systems", default=",".join(REQUIRED))
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--categories", default="")
    parser.add_argument("--items", default="")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", default="results")
    parser.add_argument("--resume")
    for flag in RULE_FLAGS:
        parser.add_argument("--" + flag.replace("_", "-"), type=int, dest=flag)
    parser.add_argument("--no-debug-tests", action="store_true")
    parser.add_argument("--allow-unverified", action="store_true", help="development only")
    parser.add_argument("--expect-test-digest", default="")
    parser.add_argument("--allow-repeat-test", action="store_true")
    parser.add_argument("--mock", action="store_true", help="use the MOCK provider (smoke test)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-determinism", action="store_true")
    return parser.parse_args(argv)


def parse_repos(entries: list[str] | None) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    for entry in entries or []:
        name, separator, folder = entry.partition("=")
        if not separator or not name.strip() or not folder.strip():
            raise ValueError(f"--repo must look like ID=PATH, got {entry!r}")
        roots[name.strip()] = Path(folder.strip().strip('"'))
    return roots


def split_list(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split(",") if part.strip())


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(load_settings().log_level)
    result = load_benchmark(args.benchmark)
    for problem in result.problems:
        print(problem)
    if result.benchmark is None:
        print("ERROR: the benchmark is not valid", file=sys.stderr)
        return 1
    try:
        changes = {f: getattr(args, f) for f in RULE_FLAGS if getattr(args, f) is not None}
        if args.no_debug_tests:
            changes["debug_tests"] = False
        rules = dataclasses.replace(Rules(), **changes)
        plan = RunPlan(
            result.benchmark, Path(args.benchmark), parse_repos(args.repo),
            split_list(args.systems), args.split, split_list(args.categories),
            split_list(args.items), args.limit, rules, args.allow_unverified,
            args.expect_test_digest, args.allow_repeat_test,
        )
        llm = make_llm(rules, args.mock)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    out_root = Path(args.out)
    items = selected_items(plan)
    resume = Path(args.resume) if args.resume else None
    if args.check_determinism:
        try:
            found = check_determinism(llm, "Reply with the single word: ready.")
        except LLMError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(f"Determinism check: identical={found['identical']} hashes={found['hashes']}")
        return 0 if found["identical"] else 4
    print("\n".join(plan_lines(plan, items)))
    reasons = check_plan(plan, items, out_root, resume.name if resume else "", args.mock)
    for reason in reasons:
        print(f"REFUSED: {reason}")
    if args.dry_run:
        print("No reasons to refuse." if not reasons else "")
        return 3 if reasons else 0
    if reasons:
        return 3
    out_root.mkdir(parents=True, exist_ok=True)

    def progress(done: int, total: int, label: str) -> None:
        if done % 5 == 0 or done == total:
            print(f"  {done}/{total} {label}")

    try:
        summary = run_experiment(plan, llm, make_embedder(), out_root, resume, progress)
    except RunRefused as exc:
        print("\n".join(f"REFUSED: {r}" for r in exc.reasons))
        return 3
    except RunConfigMismatch as exc:
        print(f"REFUSED: {exc}")
        return 3
    except (EmbeddingError, LLMError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"\nRun folder: {summary.run_dir}\nFingerprint: {summary.fingerprint}")
    print(f"Records written: {summary.written} (resumed over {summary.skipped})")
    print(f"LLM errors: {summary.llm_errors} | internal errors: {summary.internal_errors}")
    return 4 if (summary.llm_errors or summary.internal_errors) else 0


if __name__ == "__main__":
    sys.exit(main())