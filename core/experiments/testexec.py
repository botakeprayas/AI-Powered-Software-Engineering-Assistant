"""Test execution success (Phase 9): does a model-written test reproduce the bug on the buggy
code and pass once the HUMAN's gold patch is applied?

The model's own fix is never used here, so the model is not graded by itself. Everything runs in
the Phase 6 disposable sandbox (a temporary copy, minimal environment, timeout, best-effort
guard). Dependencies of the evaluated repository must be installed in this application's venv.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path

from core.bugs.traceback_parser import parse_traceback
from core.bugs.verify import FIX_INEFFECTIVE, VERIFIED, decide
from core.experiments.benchmark import DEBUGGING, Item, check_against_repos
from core.experiments.rundata import RunData, benchmark_matches
from core.impact.diff_parser import ADDED, DELETED, RENAMED, Hunk, parse_diff
from core.repo.extractor import normalize_newlines
from core.sandbox.config import SandboxConfig
from core.sandbox.runner import Sandbox, SandboxError

TAIL_CHARS = 800
VERDICT_NAMES = {FIX_INEFFECTIVE: "fails_after_gold_patch"}


class PatchError(ValueError):
    """The gold patch cannot be applied, phrased for the user."""


class ExecRefused(Exception):
    """Test execution was not started, for the listed reasons."""

    def __init__(self, reasons: list[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = list(reasons)


def _apply_hunks(path: str, lines: list[str], hunks: list[Hunk]) -> list[str]:
    out: list[str] = []
    pos = 0
    for hunk in hunks:
        start = hunk.old_text[0][0] - 1 if hunk.old_text else hunk.old_start
        if start < pos:
            raise PatchError(f"{path}: hunks overlap or are out of order")
        for number, text in hunk.old_text:
            if number < 1 or number > len(lines) or lines[number - 1].rstrip() != text.rstrip():
                raise PatchError(f"{path}: line {number} does not match the patch's context")
        out += lines[pos:start]
        out += [text for _, text in hunk.new_text]
        pos = start + len(hunk.old_text)
    return out + lines[pos:]


def apply_diff(box: Sandbox, diff_text: str) -> list[str]:
    """Apply a unified diff inside a sandbox copy. Only modifications and added files are
    supported. Returns the paths that were written."""
    parsed = parse_diff(diff_text)
    if not parsed.files:
        raise PatchError("the patch contains no file changes")
    touched: list[str] = []
    for file_diff in parsed.files:
        shown = file_diff.display_path
        if file_diff.binary or file_diff.status in (DELETED, RENAMED):
            raise PatchError(f"{shown}: binary, deleted or renamed files are not supported")
        if not file_diff.new_path:
            raise PatchError(f"{shown}: the patch has no target path")
        if any(h.truncated for h in file_diff.hunks):
            raise PatchError(f"{shown}: the patch is incomplete (a hunk is cut off)")
        path = file_diff.new_path
        if file_diff.status == ADDED:
            if box.exists(path):
                raise PatchError(f"{path} already exists")
            lines = [text for hunk in file_diff.hunks for _, text in hunk.new_text]
            box.write_file(path, "\n".join(lines) + "\n")
        elif file_diff.hunks:
            try:
                current = box.read_text(path)
            except (OSError, UnicodeDecodeError, SandboxError) as exc:
                raise PatchError(f"{path} could not be read: {exc}") from exc
            old = normalize_newlines(current).split("\n")
            box.write_file(path, "\n".join(_apply_hunks(path, old, file_diff.hunks)))
        touched.append(path)
    return touched


def _tail(result) -> str:
    return (result.stdout or "")[-TAIL_CHARS:]


def run_gold_sanity(item: Item, root: Path, base_dir: Path, config: SandboxConfig) -> dict:
    """Your regression tests must fail on the buggy code and pass with your gold patch.
    They must exist in the pinned repository version. If not, the item is excluded."""
    debug = item.debug
    tests = list(debug.regression_tests)
    try:
        diff = (Path(base_dir) / debug.gold_patch_file).read_text(encoding="utf-8-sig")
        with Sandbox(root, config) as box:
            before = box.run_pytest(tests)
        with Sandbox(root, config) as box:
            apply_diff(box, diff)
            after = box.run_pytest(tests)
    except (OSError, PatchError, SandboxError) as exc:
        return {"ok": False, "reasons": [str(exc)], "before": None, "after": None}
    reasons = []
    if before.status != "failed":
        reasons.append(
            f"the regression tests do not FAIL on the buggy code (status: {before.status})"
        )
    if after.status != "passed":
        reasons.append(
            f"the regression tests do not PASS with the gold patch (status: {after.status})"
        )
    return {"ok": not reasons, "reasons": reasons, "before": before.status, "after": after.status}


def execute_draft(
    draft: dict | None, item: Item, root: Path, base_dir: Path, config: SandboxConfig,
    exception_type: str,
) -> dict:
    """Run one logged test draft before and after the gold patch."""
    if not draft or draft.get("status") != "drafted" or not draft.get("code"):
        status = (draft or {}).get("status", "missing")
        reasons = [f"no usable test draft ({status})"]
        return {"verdict": "no_test", "success": False, "reasons": reasons}
    path = draft["path"]
    try:
        diff = (Path(base_dir) / item.debug.gold_patch_file).read_text(encoding="utf-8-sig")
        with Sandbox(root, config) as box:
            if box.exists(path):
                return {"verdict": "inconclusive", "success": False,
                        "reasons": [f"{path} already exists in the repository"]}
            box.write_file(path, draft["code"])
            before = box.run_pytest([path])
        first = decide(before, None, path, [], exception_type)
        if not first.reproduced:
            return {"verdict": VERDICT_NAMES.get(first.verdict, first.verdict), "success": False,
                    "reasons": list(first.reasons), "before_tail": _tail(before)}
        with Sandbox(root, config) as box:
            apply_diff(box, diff)
            box.write_file(path, draft["code"])
            after = box.run_pytest([path])
    except (OSError, PatchError, SandboxError) as exc:
        return {"verdict": "inconclusive", "success": False, "reasons": [str(exc)]}
    final = decide(before, after, path, [], exception_type)
    return {
        "verdict": VERDICT_NAMES.get(final.verdict, final.verdict),
        "success": final.verdict == VERIFIED, "reasons": list(final.reasons),
        "before_tail": _tail(before), "after_tail": _tail(after),
    }


def exception_for(item: Item, base_dir: Path) -> str:
    try:
        text = (Path(base_dir) / item.debug.traceback_file).read_text(encoding="utf-8-sig")
    except OSError:
        return ""
    return parse_traceback(text).exception_type


def run_test_execution(
    run: RunData, benchmark_path: Path, repo_roots: Mapping[str, Path],
    config: SandboxConfig | None = None, progress: Callable[[str], None] | None = None,
) -> dict:
    """Execute the debugging test drafts of a run. Items whose gold sanity check fails are
    EXCLUDED and listed. Every other debugging answer counts, so a missing draft is a failure."""
    config = config or SandboxConfig()
    base_dir = Path(benchmark_path).parent
    reasons: list[str] = []
    if not benchmark_matches(run.header, benchmark_path):
        reasons.append("the benchmark file changed since the run (its hash differs)")
    problems = check_against_repos(run.benchmark, repo_roots, base_dir)
    reasons += [str(p) for p in problems if p.severity == "error"]
    if reasons:
        raise ExecRefused(reasons)
    items = run.items
    debugging = sorted({r["item"] for r in run.answers if items[r["item"]].category == DEBUGGING})
    sanity = {}
    for item_id in debugging:
        item = items[item_id]
        if progress:
            progress(f"checking the gold patch of {item_id}")
        sanity[item_id] = run_gold_sanity(item, Path(repo_roots[item.repo]), base_dir, config)
    records = []
    for rec in sorted(run.answers, key=lambda r: (r["item"], r["system"], r["repeat"])):
        item = items[rec["item"]]
        if item.category != DEBUGGING:
            continue
        base = {"item": rec["item"], "system": rec["system"], "repeat": rec["repeat"]}
        if not sanity[rec["item"]]["ok"]:
            records.append({**base, "excluded": True, "success": None, "verdict": "excluded",
                            "reasons": sanity[rec["item"]]["reasons"]})
            continue
        if progress:
            progress(f"{rec['item']} {rec['system']}")
        draft = rec.get("test_draft")
        outcome = execute_draft(
            draft, item, Path(repo_roots[item.repo]), base_dir, config,
            exception_for(item, base_dir),
        )
        draft_status = (draft or {}).get("status")
        records.append({**base, "excluded": False, "draft_status": draft_status, **outcome})
    summary: dict = {}
    for system in run.systems:
        mine = [r for r in records if r["system"] == system and not r["excluded"]]
        if mine:
            wins = sum(1 for r in mine if r["success"])
            summary[system] = {
                "attempted": len(mine), "success": wins, "rate": wins / len(mine),
                "verdicts": dict(Counter(r["verdict"] for r in mine)),
            }
    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": run.header.get("run_id"), "sandbox_timeout": config.timeout_seconds,
        "sanity": sanity, "records": records, "summary": summary,
        "excluded_items": [i for i, s in sanity.items() if not s["ok"]],
        "note": (
            "success = fails on the buggy code with the reported exception AND passes with "
            "the gold patch; a missing draft counts as a failure"
        ),
    }


def load_testexec(path: str | Path) -> dict[tuple, float | None]:
    """{(item, system, repeat): 1.0 / 0.0, or None when the item was excluded}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        (r["item"], r["system"], r["repeat"]): None if r["excluded"] else float(bool(r["success"]))
        for r in data["records"]
    }