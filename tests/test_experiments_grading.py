import csv

import pytest
from experiments_helpers import good_data

from core.experiments.benchmark import parse_benchmark
from core.experiments.grading import (
    answer_text,
    audit_summary,
    export_answer_sheet,
    export_audit_sheet,
    read_answer_grades,
    read_audit_grades,
)
from core.experiments.rundata import RunData


def rec(system, text, repeat=0, kept=True, status="answered", item="q001", code=True):
    ev = {"id": "E1", "file": "pkg/rates.py", "start": 4, "end": 6}
    if code:
        ev["code"] = "def tax(amount):\n    return amount * 1.1"
    return {
        "type": "answer", "item": item, "system": system, "repeat": repeat, "status": status,
        "abstained": False, "evidence": [ev],
        "claims": [{"label": "F1", "kind": "fact", "text": text, "evidence_ids": ["E1"],
                    "kept": kept, "verdict": "supported"}],
    }


def make_run(tmp_path, answers):
    bench = parse_benchmark(good_data("a" * 64)).benchmark
    header = {"systems": ["B1", "B2", "B3"]}
    return RunData(tmp_path, header, bench, [], answers, [], None, [])


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fill(path, values, column="grade"):
    rows = read(path)
    names = list(rows[0].keys())
    for row, value in zip(rows, values, strict=True):
        row[column] = value
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def answers():
    return [
        rec("B1", "alpha claim"), rec("B2", "bravo claim"),
        rec("B3", "charlie claim", kept=False),  # no kept claim: graded automatically as 0
        rec("B1", "delta claim", status="error"),  # an error: not on the sheet
        rec("B1", "echo claim", item="q004"),  # an unanswerable item: not on the sheet
    ]


def test_the_answer_sheet_hides_the_systems_and_the_key_holds_them(tmp_path, answers):
    out = tmp_path / "grading"
    summary = export_answer_sheet(make_run(tmp_path, answers), out, seed=1)
    assert summary["rows"] == 2
    sheet = (out / "answer_sheet.csv").read_text(encoding="utf-8-sig")
    assert "alpha claim" in sheet and "bravo claim" in sheet
    for hidden in ("B1", "B2", "B3", "charlie", "delta", "echo"):
        assert hidden not in sheet
    rows = read(out / "answer_sheet.csv")
    assert {r["gold_locations"] for r in rows} == {"pkg/rates.py:4-6"}
    assert all(r["required_facts"] == "f1: It returns the amount times 1.1." for r in rows)
    assert any("- alpha claim [pkg/rates.py:4-6]" in r["answer"] for r in rows)
    key = read(out / "answer_key.csv")
    assert sorted((k["system"], k["item"]) for k in key) == [("B1", "q001"), ("B2", "q001")]
    assert (out / "GRADING_INSTRUCTIONS.txt").exists()


def test_the_same_seed_gives_the_same_blinded_order(tmp_path, answers):
    run = make_run(tmp_path, answers)
    export_answer_sheet(run, tmp_path / "one", seed=5)
    export_answer_sheet(run, tmp_path / "two", seed=5)
    first = (tmp_path / "one" / "answer_sheet.csv").read_bytes()
    assert first == (tmp_path / "two" / "answer_sheet.csv").read_bytes()


def test_answer_text_lists_only_kept_claims_with_their_locations():
    record = rec("B1", "alpha claim")
    record["claims"].append({
        "label": "F2", "kind": "fact", "text": "dropped", "evidence_ids": ["E1"],
        "kept": False, "verdict": "unsupported",
    })
    assert answer_text(record) == "- alpha claim [pkg/rates.py:4-6]"


def test_graded_sheets_are_read_back_and_problems_are_reported_not_raised(tmp_path, answers):
    out = tmp_path / "grading"
    export_answer_sheet(make_run(tmp_path, answers), out, seed=1)
    sheet, key = out / "answer_sheet.csv", out / "answer_key.csv"
    grades, problems = read_answer_grades(sheet, key)
    assert grades == {} and len(problems) == 2 and "has no grade" in problems[0]
    fill(sheet, ["correct", "partial"])
    grades, problems = read_answer_grades(sheet, key)
    assert problems == [] and sorted(grades.values()) == ["correct", "partial"]
    assert {k[:3] for k in grades} == {("q001", "B1", 0), ("q001", "B2", 0)}
    fill(sheet, ["great", "correct"])
    grades, problems = read_answer_grades(sheet, key)
    assert len(grades) == 1 and any("'great' is not one of" in p for p in problems)
    sheet.write_text("row,grade\na001,correct\na001,correct\na999,correct\n", encoding="utf-8")
    _, problems = read_answer_grades(sheet, key)
    text = " | ".join(problems)
    assert "appears twice" in text and "not in the key" in text
    assert "missing from the sheet" in text
    assert read_answer_grades(tmp_path / "nope.csv", key)[1][0].startswith("could not read")


def test_the_audit_sheet_samples_the_same_number_of_final_claims_per_system(tmp_path):
    pool = [rec("B1", f"alpha {n}", repeat=n) for n in range(3)]
    pool += [rec("B2", f"bravo {n}", repeat=n, code=False) for n in range(3)]
    out = tmp_path / "grading"
    summary = export_audit_sheet(make_run(tmp_path, pool), out, per_system=2, seed=3)
    assert summary == {"rows": 4, "per_system": {"B1": 2, "B2": 2}, "no_code": 2}
    sheet = (out / "audit_sheet.csv").read_text(encoding="utf-8-sig")
    assert "(code was not logged)" in sheet and "return amount * 1.1" in sheet
    assert "B1" not in sheet and "B2" not in sheet
    verdicts = ["supported", "not_supported", "partial", "unclear"]
    fill(out / "audit_sheet.csv", verdicts, "judgment")
    grades, problems = read_audit_grades(out / "audit_sheet.csv", out / "audit_key.csv")
    assert problems == [] and len(grades) == 4
    assert all(len(key) == 4 and key[3] == "F1" for key in grades)


def test_the_audit_summary_reports_a_rate_with_an_interval_and_a_caveat():
    grades = {("q1", "B2", 0, "F1"): "supported", ("q2", "B2", 0, "F1"): "supported",
              ("q3", "B2", 0, "F1"): "supported", ("q4", "B2", 0, "F1"): "not_supported",
              ("q5", "B2", 0, "F1"): "unclear"}
    summary = audit_summary(grades)["B2"]
    assert (summary["sampled"], summary["judged"], summary["unclear"]) == (5, 4, 1)
    rate = summary["not_supported_rate"]
    assert rate["rate"] == 0.25 and rate["n"] == 4
    assert "not independent" in summary["note"]