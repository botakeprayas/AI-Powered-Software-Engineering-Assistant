import hashlib
import json

import pytest
from experiments_helpers import LABEL, digest_of
from experiments_metrics_helpers import debug_task, gold, make_item
from impact_helpers import make_delete_diff, make_diff, make_new_diff

from core.experiments.benchmark import parse_benchmark
from core.experiments.rundata import RunData
from core.experiments.testexec import (
    ExecRefused,
    PatchError,
    apply_diff,
    execute_draft,
    load_testexec,
    run_gold_sanity,
    run_test_execution,
)
from core.sandbox.config import SandboxConfig
from core.sandbox.runner import Sandbox

CALC = "def average(items):\n    return sum(items) / len(items)\n"
FIXED = "def average(items):\n    if not items:\n        return 0\n    return sum(items) / len(items)\n"
TEST = (
    "from pkg.calc import average\n\n\n"
    "def test_average_of_empty_list_is_zero():\n    assert average([]) == 0\n"
)
TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "pkg/calc.py", line 2, in average\n    return sum(items) / len(items)\n'
    "ZeroDivisionError: division by zero\n"
)
CONFIG = SandboxConfig(timeout_seconds=60)
GOOD_DRAFT = "from pkg.calc import average\n\n\ndef test_empty():\n    average([])\n"


def draft(code):
    return {"status": "drafted", "path": "tests/test_regression_x.py", "code": code, "attempts": 1}


@pytest.fixture
def world(tmp_path):
    root = tmp_path / "toy"
    files = {"pkg/__init__.py": '"""Pkg."""\n', "pkg/calc.py": CALC, "tests/test_calc.py": TEST}
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    base = tmp_path / "bench"
    base.mkdir()
    (base / "fix.diff").write_text(make_diff("pkg/calc.py", CALC, FIXED), encoding="utf-8")
    (base / "tb.txt").write_text(TRACEBACK, encoding="utf-8")
    task = debug_task(gold("rc", "pkg/calc.py", 2, 2))
    item = make_item(category="debugging", debug=type(task)(
        "tb.txt", task.root_cause, "fix.diff", ("tests/test_calc.py",), "injected_bug"))
    return root, base, item


def test_a_patch_is_applied_inside_the_sandbox_copy_only(world):
    root, base, _ = world
    diff = (base / "fix.diff").read_text(encoding="utf-8")
    with Sandbox(root, CONFIG) as box:
        assert apply_diff(box, diff) == ["pkg/calc.py"]
        assert "if not items" in box.read_text("pkg/calc.py")
    assert (root / "pkg" / "calc.py").read_text(encoding="utf-8") == CALC


def test_a_patch_that_does_not_fit_is_refused_not_forced(world):
    root, _, _ = world
    other = make_diff("pkg/calc.py", "def average(xs):\n    return 1\n", "def average(xs):\n    return 2\n")
    with Sandbox(root, CONFIG) as box:
        with pytest.raises(PatchError, match="does not match"):
            apply_diff(box, other)
        with pytest.raises(PatchError, match="no file changes"):
            apply_diff(box, "nothing here")
        with pytest.raises(PatchError, match="not supported"):
            apply_diff(box, make_delete_diff("pkg/calc.py", CALC))
        apply_diff(box, make_new_diff("pkg/extra.py", "x = 1\n"))
        assert box.read_text("pkg/extra.py") == "x = 1\n"
        with pytest.raises(PatchError, match="already exists"):
            apply_diff(box, make_new_diff("pkg/extra.py", "x = 2\n"))


def test_the_gold_patch_must_turn_the_regression_tests_from_failing_to_passing(world):
    root, base, item = world
    good = run_gold_sanity(item, root, base, CONFIG)
    assert good == {"ok": True, "reasons": [], "before": "failed", "after": "passed"}
    (base / "fix.diff").write_text(
        make_diff("pkg/calc.py", CALC, CALC.replace("def average", "# a comment\ndef average")),
        encoding="utf-8",
    )
    bad = run_gold_sanity(item, root, base, CONFIG)
    assert bad["ok"] is False and "PASS with the gold patch" in bad["reasons"][0]


def test_a_draft_succeeds_only_if_it_fails_before_and_passes_with_the_gold_patch(world):
    root, base, item = world
    verified = execute_draft(draft(GOOD_DRAFT), item, root, base, CONFIG, "ZeroDivisionError")
    assert verified["verdict"] == "verified" and verified["success"] is True
    assert "ZeroDivisionError" in verified["before_tail"]
    cases = {
        "from pkg.calc import average\n\n\ndef test_ok():\n    average([1, 2])\n": "test_not_reproducing",
        "from pkg.calc import average\n\n\ndef test_no():\n    assert average([2]) == 5\n": "different_failure",
        "from pkg.calc import nothing_here\n\n\ndef test_no():\n    nothing_here()\n": "test_broken",
    }
    for code, verdict in cases.items():
        outcome = execute_draft(draft(code), item, root, base, CONFIG, "ZeroDivisionError")
        assert (outcome["verdict"], outcome["success"]) == (verdict, False), code


def test_a_missing_or_unusable_draft_is_a_failure_not_an_exclusion(world):
    root, base, item = world
    for value in (None, {"status": "skipped"}, {"status": "rejected", "code": "x"}):
        outcome = execute_draft(value, item, root, base, CONFIG, "ZeroDivisionError")
        assert outcome["verdict"] == "no_test" and outcome["success"] is False


def benchmark_file(world_parts):
    root, base, _ = world_parts
    anchor = "return sum(items) / len(items)"
    data = {
        "benchmark_version": 1, "name": "te",
        "repositories": [{"id": "toy", "path": "toy", "tree_digest": digest_of(root),
                          "source": "fixture", "license": "n/a"}],
        "items": [{
            "id": "q1", "repo": "toy", "split": "dev", "category": "debugging",
            "phrasing": "paraphrase", "question": "Why does average fail on an empty list?",
            "gold": {"evidence": [{"id": "g1", "file": "pkg/calc.py", "start_line": 1,
                                   "end_line": 2, "role": "primary", "anchor": anchor}],
                     "required_facts": [{"id": "f1", "text": "It divides by zero.",
                                         "evidence": ["g1"]}]},
            "debug": {"traceback_file": "tb.txt",
                      "root_cause": {"file": "pkg/calc.py", "start_line": 2, "end_line": 2,
                                     "anchor": anchor},
                      "gold_patch_file": "fix.diff", "regression_tests": ["tests/test_calc.py"],
                      "origin": "injected_bug"},
            "label": dict(LABEL),
        }],
    }
    path = base / "bench.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    result = parse_benchmark(data)
    assert result.ok, [str(p) for p in result.errors]
    return path, result.benchmark


def make_run(path, benchmark, tmp_path):
    header = {"run_id": "r1", "systems": ["B3", "B4"],
              "benchmark": {"file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
    answers = [
        {"type": "answer", "item": "q1", "system": "B3", "repeat": 0, "test_draft": draft(GOOD_DRAFT)},
        {"type": "answer", "item": "q1", "system": "B4", "repeat": 0,
         "test_draft": {"status": "skipped"}},
    ]
    return RunData(tmp_path, header, benchmark, [], answers, [], None, [])


def test_the_whole_test_execution_step_on_a_logged_run(world, tmp_path):
    root, base, _ = world
    path, benchmark = benchmark_file(world)
    run = make_run(path, benchmark, tmp_path)
    result = run_test_execution(run, path, {"toy": root}, CONFIG)
    assert result["sanity"]["q1"]["ok"] and result["excluded_items"] == []
    summary = result["summary"]
    assert summary["B3"]["success"] == 1 and summary["B3"]["rate"] == 1.0
    assert summary["B4"]["success"] == 0 and summary["B4"]["verdicts"] == {"no_test": 1}
    target = tmp_path / "testexec.json"
    target.write_text(json.dumps(result), encoding="utf-8")
    assert load_testexec(target) == {("q1", "B3", 0): 1.0, ("q1", "B4", 0): 0.0}


def test_an_item_whose_gold_patch_does_not_work_is_excluded_not_counted(world, tmp_path):
    root, base, _ = world
    path, benchmark = benchmark_file(world)
    (base / "fix.diff").write_text(
        make_diff("pkg/calc.py", CALC, CALC.replace("def average", "# a comment\ndef average")),
        encoding="utf-8",
    )
    result = run_test_execution(make_run(path, benchmark, tmp_path), path, {"toy": root}, CONFIG)
    assert result["excluded_items"] == ["q1"] and result["summary"] == {}
    assert all(r["excluded"] and r["success"] is None for r in result["records"])


def test_a_changed_benchmark_file_is_refused_before_anything_runs(world, tmp_path):
    root, _, _ = world
    path, benchmark = benchmark_file(world)
    run = make_run(path, benchmark, tmp_path)
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ExecRefused, match="changed since the run"):
        run_test_execution(run, path, {"toy": root}, CONFIG)