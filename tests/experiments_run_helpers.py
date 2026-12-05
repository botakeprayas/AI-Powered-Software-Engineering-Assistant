"""Fixtures for the Phase 9 runner tests.

The 'gold' here is DERIVED from the files by line search, only so that the validator accepts the
fixture. It is test scaffolding. It is never used for results and is not a gold answer.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from experiments_helpers import LABEL, digest_of
from impact_helpers import make_diff, replace_line
from memory_helpers import copy_sample

from core.experiments.benchmark import load_benchmark
from core.experiments.config import Rules
from core.experiments.runner import RunPlan

TAX_LINE = "return round(amount * (1 + TAX_RATE), 2)"
TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "app.py", line 7, in main\n    return checkout([10, 20], 10)\n'
    "ZeroDivisionError: division by zero\n"
)
FIX_DIFF = "--- a/pricing/rates.py\n+++ b/pricing/rates.py\n"
KNOWN_TESTS = [
    "tests/test_rates.py::test_apply_tax",
    "tests/test_invoice.py::test_invoice_total",
    "tests/test_invoice.py::test_tax_only",
    "tests/test_checkout.py::test_checkout",
]


def locate(root: Path, rel: str, text: str) -> int:
    lines = (root / rel).read_text(encoding="utf-8").split("\n")
    for number, line in enumerate(lines, start=1):
        if text in line:
            return number
    raise AssertionError(f"{text!r} was not found in {rel}")


def ev(root: Path, ident: str, rel: str, first: str, last: str | None = None) -> dict:
    start = locate(root, rel, first)
    end = locate(root, rel, last) if last else start
    return {"id": ident, "file": rel, "start_line": start, "end_line": end, "role": "primary",
            "anchor": first.strip()}


def _item(item_id, category, question, gold, split="dev", **extra) -> dict:
    return {"id": item_id, "repo": "imp", "split": split, "category": category,
            "phrasing": "paraphrase", "question": question, "gold": gold,
            "label": dict(LABEL), **extra}


def benchmark_data(root: Path) -> dict:
    tax = ev(root, "g1", "pricing/rates.py", "def apply_tax(amount):", TAX_LINE)
    checkout = ev(root, "g1", "shop/checkout.py", "return invoice_total(cart, percent)")
    invoice = ev(root, "g2", "pricing/invoice.py", "return apply_tax(apply_discount(subtotal")
    items = [
        _item("q001", "single_file", "How is sales tax added to an amount?",
              {"evidence": [tax], "required_facts": [
                  {"id": "f1", "text": "Tax is multiplied in.", "evidence": ["g1"]}]}),
        _item("q002", "cross_file", "Where does the checkout get its final price from?",
              {"evidence": [checkout, invoice], "required_facts": [
                  {"id": "f1", "text": "Checkout asks for a total.", "evidence": ["g1"]},
                  {"id": "f2", "text": "The total applies tax.", "evidence": ["g2"]}]}),
        _item("q003", "unanswerable", "How does the refund workflow handle partial refunds?",
              {"unanswerable_kind": "plausible_but_absent",
               "unanswerable_reason": "No refund code exists.",
               "absence_check": "Searched every file for 'refund'."}),
        _item("q004", "impact", "Which files and tests does this change to the tax step affect?",
              {}, impact={"diff_file": "change.diff", "base": "old",
                          "affected_files": ["app.py", "pricing/invoice.py", "shop/checkout.py"],
                          "affected_tests": KNOWN_TESTS, "derivation": "reading"}),
        _item("q005", "debugging", "Why does the tax step return a wrong value?",
              {"evidence": [tax], "required_facts": [
                  {"id": "f1", "text": "The factor is wrong.", "evidence": ["g1"]}]},
              debug={"traceback_file": "tb.txt",
                     "root_cause": {k: v for k, v in tax.items() if k not in ("id", "role")},
                     "gold_patch_file": "fix.diff",
                     "regression_tests": ["tests/test_rates.py::test_apply_tax"],
                     "origin": "injected_bug"}),
    ]
    repo = {"id": "imp", "path": str(root), "tree_digest": digest_of(root),
            "source": "fixture", "license": "n/a"}
    return {"benchmark_version": 1, "name": "run fixture", "repositories": [repo], "items": items}


def make_world(tmp_path: Path) -> SimpleNamespace:
    root = copy_sample(tmp_path / "imp")
    base = tmp_path / "bench"
    base.mkdir()
    old = (root / "pricing" / "rates.py").read_text(encoding="utf-8")
    new = replace_line(old, 8, "    return round(amount * (1 + TAX_RATE), 3)")
    (base / "change.diff").write_text(make_diff("pricing/rates.py", old, new), encoding="utf-8")
    (base / "tb.txt").write_text(TRACEBACK, encoding="utf-8")
    (base / "fix.diff").write_text(FIX_DIFF, encoding="utf-8")
    world = SimpleNamespace(root=root, base=base, path=base / "bench.json", tmp=tmp_path,
                            data=benchmark_data(root), rules=Rules())
    save(world)
    return world


def save(world) -> None:
    world.path.write_text(json.dumps(world.data), encoding="utf-8")


def plan_for(world, **overrides) -> RunPlan:
    result = load_benchmark(world.path)
    assert result.benchmark is not None, [str(p) for p in result.problems]
    values = {"benchmark": result.benchmark, "benchmark_path": world.path,
              "repo_roots": {"imp": world.root}, "rules": world.rules}
    values.update(overrides)
    return RunPlan(**values)