"""Candidates for HUMAN labeling. These are NOT gold answers.

Examples (from the project root):
  python scripts\\bench_label_helper.py find --repo REPO "def parse("
  python scripts\\bench_label_helper.py symbols --repo REPO --file pkg\\core.py
  python scripts\\bench_label_helper.py show --repo REPO --file pkg\\core.py --start 10 --end 25
REPO stands for the folder of the repository you are labeling.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.experiments.labeling import (  # noqa: E402
    LabelingError,
    find_text,
    show_range,
    symbols_in_file,
)

BANNER = "CANDIDATES FROM PLAIN TEXT SEARCH - NOT GOLD. Read the code and decide for yourself."


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Candidates for human labeling")
    sub = parser.add_subparsers(dest="command", required=True)
    find = sub.add_parser("find")
    find.add_argument("--repo", required=True)
    find.add_argument("text")
    find.add_argument("--regex", action="store_true")
    find.add_argument("--case-sensitive", action="store_true")
    find.add_argument("--limit", type=int, default=40)
    symbols = sub.add_parser("symbols")
    symbols.add_argument("--repo", required=True)
    symbols.add_argument("--file", required=True)
    show = sub.add_parser("show")
    show.add_argument("--repo", required=True)
    show.add_argument("--file", required=True)
    show.add_argument("--start", type=int, required=True)
    show.add_argument("--end", type=int, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.repo.strip('"'))
    try:
        if args.command == "find":
            matches, truncated = find_text(
                root, args.text, args.regex, not args.case_sensitive, args.limit
            )
            print(BANNER)
            for m in matches:
                print(f"{m.file}:{m.line}  [{m.symbol}]  {m.text}")
            if not matches:
                print("No matches.")
            if truncated:
                print(f"(more matches exist; stopped at {args.limit})")
        elif args.command == "symbols":
            print(BANNER)
            for s in symbols_in_file(root, args.file):
                print(f"{s.qualname}  {s.kind}  {s.start_line}-{s.end_line}")
        else:
            view = show_range(root, args.file, args.start, args.end)
            print(BANNER)
            for number, text in view.lines:
                print(f"{number:>5}  {text}")
            print("\nSuggested JSON (check it, then paste into gold.evidence):")
            print(json.dumps(view.suggestion))
    except LabelingError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())