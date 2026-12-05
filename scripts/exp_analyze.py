"""Compute the Phase 9 metrics from a run folder, export grading sheets, run test execution.

Examples (from the project root):
  python scripts\\exp_analyze.py metrics --run results\\RUN_FOLDER
  python scripts\\exp_analyze.py grading-export --run results\\RUN_FOLDER
  python scripts\\exp_analyze.py metrics --run RUN --grades a.csv --grade-key k.csv
  python scripts\\exp_analyze.py testexec --run RUN --benchmark B.json --repo r1=PATH

Exit codes: 0 done, 3 refused, 1 bad input.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.experiments.analysis import DEFAULT_SEED, analyze, write_outputs  # noqa: E402
from core.experiments.grading import (  # noqa: E402
    export_answer_sheet,
    export_audit_sheet,
    read_answer_grades,
    read_audit_grades,
)
from core.experiments.rundata import RunLoadError, load_run  # noqa: E402
from core.experiments.testexec import ExecRefused, run_test_execution  # noqa: E402
from core.logging_config import setup_logging  # noqa: E402
from core.sandbox.config import load_sandbox_config  # noqa: E402
from core.settings import load_settings  # noqa: E402

SHOWN = (
    ("multi_file", "fact_coverage"), ("multi_file", "human_correct"), ("multi_file", "recall@5"),
    ("unanswerable", "abstain_correct"), ("impact", "impact_files_r@5"),
    ("impact", "impact_files_p@5"), ("debugging", "test_exec_success"), ("all", "wall_seconds"),
)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 9 analysis")
    sub = parser.add_subparsers(dest="command", required=True)
    metrics = sub.add_parser("metrics")
    metrics.add_argument("--run", required=True)
    metrics.add_argument("--out")
    metrics.add_argument("--seed", type=int, default=DEFAULT_SEED)
    metrics.add_argument("--resamples", type=int, default=10_000)
    metrics.add_argument("--grades")
    metrics.add_argument("--grade-key")
    metrics.add_argument("--audit-grades")
    metrics.add_argument("--audit-key")
    metrics.add_argument("--testexec")
    export = sub.add_parser("grading-export")
    export.add_argument("--run", required=True)
    export.add_argument("--out")
    export.add_argument("--seed", type=int, default=DEFAULT_SEED)
    export.add_argument("--audit-per-system", type=int, default=15)
    execute = sub.add_parser("testexec")
    execute.add_argument("--run", required=True)
    execute.add_argument("--benchmark", required=True)
    execute.add_argument("--repo", action="append", metavar="ID=PATH")
    execute.add_argument("--timeout", type=float)
    execute.add_argument("--out")
    return parser.parse_args(argv)


def parse_repos(entries: list[str] | None) -> dict[str, Path]:
    roots = {}
    for entry in entries or []:
        name, separator, folder = entry.partition("=")
        if not separator or not name.strip() or not folder.strip():
            raise ValueError(f"--repo must look like ID=PATH, got {entry!r}")
        roots[name.strip()] = Path(folder.strip().strip('"'))
    return roots


def cmd_metrics(args: argparse.Namespace) -> int:
    human = audit = None
    problems = []
    if args.grades or args.grade_key:
        if not (args.grades and args.grade_key):
            raise ValueError("--grades and --grade-key go together")
        human, found = read_answer_grades(Path(args.grades), Path(args.grade_key))
        problems += found
    if args.audit_grades or args.audit_key:
        if not (args.audit_grades and args.audit_key):
            raise ValueError("--audit-grades and --audit-key go together")
        audit, found = read_audit_grades(Path(args.audit_grades), Path(args.audit_key))
        problems += found
    result = analyze(args.run, args.seed, args.resamples, human, audit, args.testexec)
    result["warnings"] += [f"grading problem: {p}" for p in problems]
    json_path, csv_path = write_outputs(result, args.out or args.run)
    for warning in result["warnings"]:
        print(f"WARNING: {warning}")
    for system in result["run"]["systems"]:
        parts = []
        for group, metric in SHOWN:
            entry = result["summary"].get(system, {}).get(group, {}).get(metric)
            if entry is not None:
                low = ""
                if entry.get("low") is not None:
                    low = f" [{entry['low']:.2f}-{entry['high']:.2f}]"
                parts.append(f"{group}/{metric}={entry['mean']:.2f}{low}")
        print(f"{system}: " + ("; ".join(parts) or "no metrics"))
    print(f"\nWrote {json_path}\nWrote {csv_path}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    run = load_run(args.run)
    out = Path(args.out or Path(args.run) / "grading")
    answers = export_answer_sheet(run, out, args.seed)
    audit = export_audit_sheet(run, out, args.audit_per_system, args.seed)
    print(f"Answer sheet: {answers['rows']} row(s) in {out}\\answer_sheet.csv")
    print(
        f"Audit sheet: {audit['rows']} row(s) ({audit['per_system']}); "
        f"logged without code: {audit['no_code']}"
    )
    print(
        "Grade the sheets WITHOUT opening answer_key.csv or audit_key.csv. "
        "See GRADING_INSTRUCTIONS.txt."
    )
    return 0


def cmd_testexec(args: argparse.Namespace) -> int:
    run = load_run(args.run)
    config = load_sandbox_config()
    if args.timeout is not None:
        config = dataclasses.replace(config, timeout_seconds=args.timeout)
    result = run_test_execution(
        run, Path(args.benchmark), parse_repos(args.repo), config, lambda s: print(f"  {s}")
    )
    target = Path(args.out or Path(args.run) / "testexec.json")
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for system, entry in result["summary"].items():
        print(f"{system}: {entry['success']}/{entry['attempted']} succeeded {entry['verdicts']}")
    if result["excluded_items"]:
        print(f"Excluded (gold sanity check failed): {', '.join(result['excluded_items'])}")
    print(f"Wrote {target}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(load_settings().log_level)
    handlers = {"metrics": cmd_metrics, "grading-export": cmd_export, "testexec": cmd_testexec}
    try:
        return handlers[args.command](args)
    except ExecRefused as exc:
        print("\n".join(f"REFUSED: {r}" for r in exc.reasons))
        return 3
    except (RunLoadError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())