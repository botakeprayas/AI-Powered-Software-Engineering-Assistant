"""Build the Phase 9 report (Markdown, tables, charts, error analysis) from an analyzed run.

Examples (from the project root):
  python scripts\\exp_report.py --run results\\<run folder>
  python scripts\\exp_report.py --run results\\<run folder> --novelty-file my_novelty_text.md

Run `exp_analyze.py metrics` first. Exit codes: 0 done, 1 bad input.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.experiments.report import development_reasons, write_report  # noqa: E402
from core.experiments.rundata import RunLoadError  # noqa: E402


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Phase 9 report")
    parser.add_argument("--run", required=True)
    parser.add_argument("--analysis")
    parser.add_argument("--out")
    parser.add_argument("--first", default="B4")
    parser.add_argument("--second", default="B2")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--novelty-file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        novelty = ""
        if args.novelty_file:
            novelty = Path(args.novelty_file).read_text(encoding="utf-8-sig")
        result = write_report(args.run, args.analysis, args.out, args.first, args.second,
                              args.seed, novelty)
    except (OSError, ValueError, RunLoadError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if result["development"]:
        print("DEVELOPMENT REPORT: do not quote these numbers as results (see the banner).")
    print(f"Report: {result['report']}")
    print(f"Error analysis: {result['cases']}")
    print(f"Figures: {len(result['figures'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())