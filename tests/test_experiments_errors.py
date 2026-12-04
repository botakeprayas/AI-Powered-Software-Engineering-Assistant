import pytest
from experiments_metrics_helpers import (
    answer_rec,
    claim,
    evidence,
    gold,
    impact_rec,
    impact_task,
    make_item,
)

from core.experiments.errors import (
    determinism_summary,
    diagnose_answer,
    diagnose_impact,
    outcome,
    tag_counts,
)

ITEM = make_item(evidence=[gold("g1", "a.py", 1, 5)])
GOOD = evidence("E1", "a.py", 2, 4)
OTHER = evidence("E2", "x.py", 1, 2)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [(1.0, 0.0, "win"), (0.0, 1.0, "loss"), (1.0, 1.0, "tie_both_ok"),
     (0.5, 0.5, "tie_both_fail"), (None, 1.0, "missing"), (0.5, None, "missing")],
)
def test_outcomes_compare_the_primary_metric_of_two_systems(first, second, expected):
    assert outcome(first, second) == expected


def test_a_retrieval_miss_and_wrong_citations_are_told_apart():
    miss = answer_rec(evidence_list=[OTHER], claims=[claim("F1", ["E2"])])
    assert diagnose_answer(ITEM, miss) == ["retrieval_miss"]
    wrong = answer_rec(evidence_list=[GOOD, OTHER], claims=[claim("F1", ["E2"])])
    assert diagnose_answer(ITEM, wrong) == ["cited_wrong_code"]


def test_validation_that_removed_a_gold_citing_claim_is_named():
    rec = answer_rec(evidence_list=[GOOD], claims=[claim("F1", ["E1"], kept=False)],
                     status="insufficient", abstained=True, abstained_by="validation",
                     removed_claims=[{"label": "F1"}])
    assert diagnose_answer(ITEM, rec) == [
        "abstained_by_validation", "validation_removed_gold_citing_claim",
    ]


def test_graph_neighbours_that_displaced_the_gold_code_are_named():
    graph = answer_rec(evidence_list=[OTHER], claims=[claim("F1", ["E2"])], graph=True)
    baseline = answer_rec(evidence_list=[GOOD], claims=[claim("F1", ["E1"])])
    assert diagnose_answer(ITEM, graph, baseline) == ["retrieval_miss", "gold_displaced_by_graph"]


def test_errors_and_unanswerable_questions():
    assert diagnose_answer(ITEM, answer_rec(status="error")) == ["error"]
    unanswerable = make_item(category="unanswerable")
    assert diagnose_answer(unanswerable, answer_rec(abstained=True)) == []
    assert diagnose_answer(unanswerable, answer_rec()) == ["answered_unanswerable"]


def test_impact_diagnosis_names_missed_and_only_inferred_gold_files():
    item = make_item(category="impact", impact=impact_task(["f1.py", "f2.py"]))
    rec = impact_rec(files=[{"path": "f1.py", "rank": 1, "status": "inferred"}],
                     changed_units=[{"key": "k"}])
    assert diagnose_impact(item, rec) == [
        "gold_file_only_inferred:f1.py", "gold_file_not_predicted:f2.py",
    ]
    assert diagnose_impact(item, impact_rec())[0] == "no_changed_code_mapped"


def test_tag_counts_count_only_losses_by_default():
    cases = [{"outcome": "loss", "tags": ["retrieval_miss", "gold_file_not_predicted:a.py"]},
             {"outcome": "loss", "tags": ["retrieval_miss"]},
             {"outcome": "win", "tags": ["baseline:retrieval_miss"]}]
    assert tag_counts(cases) == {"retrieval_miss": 2, "gold_file_not_predicted": 1}


def test_the_determinism_summary_lists_unstable_items():
    rows = [{"system": "B2", "item": "q1", "repeats": 3, "stable": 1.0},
            {"system": "B2", "item": "q2", "repeats": 3, "stable": 0.0},
            {"system": "B4", "item": "q1", "repeats": 1, "stable": None}]
    found = determinism_summary({"run": {"systems": ["B2", "B4"], "rules": {"seed": 5},
                                         "ollama": None}, "per_item": rows})
    assert found["measured"] and found["seed"] == 5
    assert found["systems"]["B2"] == {"items_repeated": 2, "stable": 1, "unstable": ["q2"]}
    assert found["systems"]["B4"]["items_repeated"] == 0