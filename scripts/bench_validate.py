"""Validate a benchmark file against the repositories it was labeled on.

Examples (from the project root):
  python scripts\\bench_validate.py benchmarks\\bench.json
  python scripts\\bench_validate.py benchmarks\\bench.json --repo r1=C:\\repos\\foo --strict
  python scripts\\bench_validate.py benchmarks\\bench.json --digest test

Exit codes: 0 = no errors, 3 = errors found, 1 = bad input.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.experiments.benchmark import (  # noqa: E402
    SPLITS,
    check_against_repos,
    check_balance,
    check_labels,
    format_summary,
    load_benchmark,
)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a Phase 9 benchmark file")
    parser.add_argument("benchmark")
    parser.add_argument("--repo", action="append", metavar="ID=PATH",
                        help="the folder of a repository (repeat for several)")
    parser.add_argument("--strict", action="store_true",
                        help="treat unverified or non-blind labels as errors")
    parser.add_argument("--digest", choices=SPLITS, help="print the digest of one split")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    path = Path(args.benchmark)
    roots: dict[str, Path] = {}
    for entry in args.repo or []:
        name, separator, folder = entry.partition("=")
        if not separator or not name.strip() or not folder.strip():
            print(f"ERROR: --repo must look like ID=PATH, got {entry!r}", file=sys.stderr)
            return 1
        roots[name.strip()] = Path(folder.strip().strip('"'))
    if not path.is_file():
        print(f"ERROR: benchmark file not found: {path}", file=sys.stderr)
        return 1

    result = load_benchmark(path)
    problems = list(result.problems)
    benchmark = result.benchmark
    if benchmark is not None:
        problems += check_labels(benchmark, args.strict)
        problems += check_balance(benchmark)
        if roots:
            problems += check_against_repos(benchmark, roots, path.parent)
    for problem in problems:
        print(problem)
    errors = sum(1 for p in problems if p.severity == "error")
    warnings = len(problems) - errors
    print(f"\n{errors} error(s), {warnings} warning(s)")
    if benchmark is not None:
        print(format_summary(benchmark))
    print("Repository check: " + ("done" if roots else "NOT done (give --repo ID=PATH)"))
    if errors:
        return 3
    if args.digest and benchmark is not None:
        digest = benchmark.digests.get(args.digest, "(no items)")
        print(f"\nDigest of the {args.digest} split: {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())