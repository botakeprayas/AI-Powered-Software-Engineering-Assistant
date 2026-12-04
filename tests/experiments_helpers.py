"""Helpers for the Phase 9 tests.

Everything here is a TEST FIXTURE: a tiny repository and a tiny benchmark whose "gold answers"
were written by hand only to exercise the validator. They are never used for results.
"""

from __future__ import annotations

from pathlib import Path

from core.memory.hashing import tree_digest
from core.memory.manifest import build_manifest

RATES = (
    '"""Rates."""\n\n\ndef tax(amount):\n    """Add tax."""\n    return amount * 1.1\n\n\n'
    'def discount(amount):\n    """Take off ten percent."""\n    return amount * 0.9\n'
)
INVOICE = (
    '"""Invoice."""\nfrom pkg.rates import tax\n\n\ndef total(amount):\n'
    '    """Total with tax."""\n    return tax(amount)\n'
)
TEST_INVOICE = (
    "from pkg.invoice import total\n\n\ndef test_total():\n    assert total(10) > 10\n"
)
FILES = {
    "pkg/__init__.py": '"""Pkg."""\n',
    "pkg/rates.py": RATES,
    "pkg/invoice.py": INVOICE,
    "tests/test_invoice.py": TEST_INVOICE,
}
LABEL = {
    "labeler": "fx", "date": "2026-11-02", "method": "read_code", "verified": True,
    "verified_by": "fx", "verified_date": "2026-11-03", "blind_to_system_output": True,
    "notes": "",
}


def make_repo(root: Path) -> Path:
    for rel, text in FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    return root


def digest_of(root: Path) -> str:
    return tree_digest(build_manifest(root).files)


def write_helper_files(base: Path) -> None:
    (base / "tb.txt").write_text("Traceback (most recent call last):\n", encoding="utf-8")
    (base / "fix.diff").write_text("--- a/pkg/rates.py\n+++ b/pkg/rates.py\n", encoding="utf-8")
    (base / "change.diff").write_text("--- a/pkg/rates.py\n+++ b/pkg/rates.py\n", encoding="utf-8")


def _item(item_id, split, category, question, gold, phrasing="identifier", **extra) -> dict:
    return {
        "id": item_id, "repo": "toy", "split": split, "category": category,
        "phrasing": phrasing, "question": question, "gold": gold, "label": dict(LABEL), **extra,
    }


def good_data(digest: str = "", commit: str = "") -> dict:
    repo = {"id": "toy", "path": "toy", "source": "fixture", "license": "n/a"}
    if digest:
        repo["tree_digest"] = digest
    if commit:
        repo["commit"] = commit
    tax_lines = {"id": "g1", "file": "pkg/rates.py", "start_line": 4, "end_line": 6,
                 "role": "primary", "anchor": "return amount * 1.1"}
    call_line = {"id": "g1", "file": "pkg/invoice.py", "start_line": 7, "end_line": 7,
                 "anchor": "return tax(amount)"}
    cross_facts = [
        {"id": "f1", "text": "total calls tax.", "evidence": ["g1"]},
        {"id": "f2", "text": "tax multiplies by 1.1.", "evidence": ["g2"]},
    ]
    dependency_facts = [{"id": "f1", "text": "total calls tax.", "evidence": ["g1", "g2"]}]
    debug_facts = [{"id": "f1", "text": "The factor is wrong.", "evidence": ["g1"]}]
    refund_question = "How does the refund workflow handle partial refunds?"
    items = [
        _item("q001", "dev", "single_file", "What does the tax function return for an amount?",
              {"evidence": [tax_lines],
               "required_facts": [{"id": "f1", "text": "It returns the amount times 1.1.",
                                   "evidence": ["g1"]}]}),
        _item("q002", "test", "cross_file", "Where does the invoice total get its tax from?",
              {"evidence": [dict(call_line, start_line=5), dict(tax_lines, id="g2")],
               "required_facts": cross_facts}),
        _item("q003", "test", "dependency", "Which function calls the tax function?",
              {"evidence": [call_line, dict(tax_lines, id="g2", anchor="def tax(amount):")],
               "required_facts": dependency_facts}),
        _item("q004", "test", "unanswerable", refund_question,
              {"unanswerable_kind": "plausible_but_absent",
               "unanswerable_reason": "The repository has no refund code.",
               "absence_check": "Searched all files for 'refund' and read pkg/rates.py."}),
        _item("q005", "dev", "debugging", "Why does the tax function return a wrong value?",
              {"evidence": [dict(tax_lines, start_line=6)], "required_facts": debug_facts},
              debug={"traceback_file": "tb.txt",
                     "root_cause": {"file": "pkg/rates.py", "start_line": 6, "end_line": 6,
                                    "anchor": "return amount * 1.1"},
                     "gold_patch_file": "fix.diff",
                     "regression_tests": ["tests/test_invoice.py::test_total"],
                     "origin": "injected_bug"}),
        _item("q006", "test", "impact", "Which files and tests does this change to tax affect?",
              {}, impact={"diff_file": "change.diff", "base": "old",
                          "affected_files": ["pkg/invoice.py"],
                          "affected_tests": ["tests/test_invoice.py::test_total"],
                          "derivation": "reading"}),
    ]
    return {"benchmark_version": 1, "name": "fixture", "repositories": [repo], "items": items}