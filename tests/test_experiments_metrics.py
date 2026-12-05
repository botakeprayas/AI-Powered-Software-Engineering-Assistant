import pytest
from experiments_metrics_helpers import (
    answer_rec,
    claim,
    debug_task,
    entry,
    evidence,
    fact,
    gold,
    impact_rec,
    impact_task,
    make_item,
)

from core.experiments.metrics import (
    answer_scores,
    cited_evidence,
    cost_scores,
    impact_scores,
    overlaps,
    prf,
    retrieval_scores,
)

GOLD = [gold("g1", "a.py", 1, 5), gold("g2", "b.py", 10, 20), gold("g3", "c.py", 1, 3)]
FACTS = [fact("f1", "g1"), fact("f2", "g2"), fact("f3", "g3")]
RETRIEVED = [entry(1, "a.py", 3, 8), entry(2, "x.py", 1, 2), entry(3, "b.py", 15, 16),
             entry(4, "y.py", 1, 1), entry(5, "z.py", 1, 1)]
EVIDENCE = [evidence("E1", "a.py", 2, 4), evidence("E2", "b.py", 12, 14),
            evidence("E3", "b.py", 15, 18), evidence("E4", "x.py", 1, 9)]
CLAIMS = [claim("F1", ["E1"]), claim("F2", ["E2"]), claim("F3", ["E3"]), claim("F4", ["E4"])]


def cross_item(**extra):
    return make_item(evidence=GOLD, facts=FACTS, **extra)


def test_overlap_needs_the_same_file_and_a_shared_line():
    target = gold("g", "a.py", 1, 5)
    assert overlaps(entry(1, "a.py", 3, 8), target)
    assert overlaps(entry(1, "a.py", 5, 9), target)  # touches line 5
    assert not overlaps(entry(1, "a.py", 6, 9), target)
    assert not overlaps(entry(1, "b.py", 1, 5), target)


def test_recall_at_k_and_mrr_by_hand():
    scores = retrieval_scores(GOLD, RETRIEVED)
    assert scores["recall@1"] == pytest.approx(1 / 3)
    assert scores["recall@3"] == pytest.approx(2 / 3)
    assert scores["recall@5"] == scores["recall@10"] == pytest.approx(2 / 3)
    assert scores["mrr"] == 1.0
    short = retrieval_scores(GOLD, RETRIEVED, ks=(2,))
    assert short == {"recall@2": pytest.approx(1 / 3), "mrr": 1.0}


def test_mrr_is_the_reciprocal_of_the_first_relevant_rank():
    unsorted_late = [entry(3, "c.py", 2, 2), entry(1, "x.py", 1, 2), entry(2, "y.py", 1, 2)]
    assert retrieval_scores(GOLD, unsorted_late)["mrr"] == pytest.approx(1 / 3)
    assert retrieval_scores(GOLD, [entry(1, "x.py", 1, 2)])["mrr"] == 0.0
    assert retrieval_scores(GOLD, [])["recall@5"] == 0.0


def test_citation_correctness_and_gold_coverage_by_hand():
    rec = answer_rec(RETRIEVED, EVIDENCE, CLAIMS)
    scores = answer_scores(cross_item(), rec)
    assert [e["id"] for e in cited_evidence(rec)] == ["E1", "E2", "E3", "E4"]
    assert scores["citation_correctness"] == pytest.approx(0.75)  # 3 of 4 cited excerpts hit gold
    assert scores["gold_coverage"] == pytest.approx(2 / 3)  # 2 of 3 gold locations are cited
    assert scores["fact_coverage"] == pytest.approx(2 / 3) and scores["auto_correct"] == 0.0
    assert scores["answered"] == 1.0 and scores["recall@3"] == pytest.approx(2 / 3)
    assert scores["forbidden_hit"] == 0.0 and scores["kept_unsupported"] == 0.0


def test_all_facts_cited_is_auto_correct_unless_a_forbidden_claim_is_made():
    cites = [evidence("E1", "a.py", 2, 4), evidence("E2", "b.py", 12, 14),
             evidence("E5", "c.py", 2, 3)]
    claims = [claim("F1", ["E1"]), claim("F2", ["E2"]), claim("F3", ["E5"])]
    good = answer_scores(cross_item(), answer_rec(RETRIEVED, cites, claims))
    assert good["fact_coverage"] == 1.0 and good["auto_correct"] == 1.0
    bad_claims = [*claims[:2], claim("F3", ["E5"], text="It NEVER calls tax")]
    bad = answer_scores(cross_item(forbidden=("never calls",)),
                        answer_rec(RETRIEVED, cites, bad_claims))
    assert bad["fact_coverage"] == 1.0 and bad["forbidden_hit"] == 1.0
    assert bad["auto_correct"] == 0.0


def test_claims_removed_by_validation_do_not_count_as_cited():
    rec = answer_rec(RETRIEVED, EVIDENCE, [claim("F1", ["E1"], kept=False)])
    scores = answer_scores(cross_item(), rec)
    assert scores["citation_correctness"] is None and scores["gold_coverage"] == 0.0
    assert scores["answered"] == 0.0 and scores["claims_total"] == 1.0
    assert scores["kept_claims"] == 0.0


def test_unsupported_claims_are_counted_in_all_claims_and_in_kept_claims_separately():
    claims = [claim("F1", ["E1"], verdict="unsupported", kept=False),
              claim("F2", ["E2"], verdict="unsupported"), claim("F3", ["E3"])]
    scores = answer_scores(cross_item(), answer_rec(RETRIEVED, EVIDENCE, claims))
    assert (scores["claims_total"], scores["claims_unsupported"]) == (3.0, 2.0)
    assert (scores["kept_claims"], scores["kept_unsupported"]) == (2.0, 1.0)


def test_unanswerable_questions_score_abstention_not_correctness():
    item = make_item(category="unanswerable")
    abstained = answer_rec(abstained=True, status="insufficient")
    assert answer_scores(item, abstained)["abstain_correct"] == 1.0
    answered = answer_scores(item, answer_rec(EVIDENCE, EVIDENCE, [claim("F1", ["E1"])]))
    assert answered["abstain_correct"] == 0.0 and "false_abstain" not in answered
    failed = answer_scores(item, answer_rec(status="error"))
    assert failed["abstain_correct"] is None and failed["error"] == 1.0


def test_a_wrong_abstention_or_an_error_scores_zero_on_answerable_questions():
    rec = answer_rec(RETRIEVED, abstained=True, status="insufficient")
    abstained = answer_scores(cross_item(), rec)
    assert abstained["false_abstain"] == 1.0 and abstained["gold_coverage"] == 0.0
    assert abstained["fact_coverage"] == 0.0 and abstained["recall@5"] == pytest.approx(2 / 3)
    failed = answer_scores(cross_item(), answer_rec(status="error"))
    assert failed["false_abstain"] is None and failed["fact_coverage"] == 0.0
    assert failed["answered"] == 0.0 and failed["error"] == 1.0


def test_debugging_items_also_score_the_root_cause():
    item = make_item(category="debugging", evidence=[gold("g1", "a.py", 1, 5)],
                     facts=[fact("f1", "g1")], debug=debug_task(gold("rc", "a.py", 3, 3)))
    late = [entry(r, "x.py", 1, 1) for r in (1, 2, 3, 4, 5)] + [entry(6, "a.py", 1, 5)]
    rec = answer_rec(late, [evidence("E1", "a.py", 2, 4)], [claim("F1", ["E1"])])
    scores = answer_scores(item, rec)
    assert scores["root_cause_cited"] == 1.0
    assert scores["root_cause_hit@5"] == 0.0 and scores["root_cause_hit@8"] == 1.0


def test_cost_scores_keep_unmeasured_values_as_none():
    timed = cost_scores(answer_rec())
    assert timed["llm_seconds"] == 1.5 and timed["prompt_tokens"] == 100
    assert timed["n_llm_calls"] == 1.0 and timed["wall_seconds"] == 2.0
    untimed_llm = {"calls": [], "n_calls": 2, "all_timed": False,
                   "llm_seconds": 3.0, "prompt_tokens": 9}
    untimed = cost_scores(answer_rec(llm=untimed_llm))
    assert untimed["llm_seconds"] is None and untimed["prompt_tokens"] is None
    assert untimed["wall_seconds"] == 2.0 and cost_scores(impact_rec())["n_llm_calls"] is None


def test_precision_recall_f1_by_hand():
    precision, recall, f1 = prf(["a", "b", "x"], {"a", "b", "c", "d"})
    assert (precision, recall) == (pytest.approx(2 / 3), pytest.approx(0.5))
    assert f1 == pytest.approx(4 / 7)
    assert prf([], {"a"}) == (None, 0.0, 0.0)  # nothing predicted: precision undefined
    assert prf(["x"], {"a"}) == (0.0, 0.0, 0.0)
    assert prf(["a"], set()) == (1.0, None, None)
    assert prf(["a", "a", "b"], {"a", "b"})[0] == 1.0  # repeats are not double counted


GOLD_FILES = ["f1.py", "f2.py", "f3.py", "f4.py"]
GOLD_TESTS = ["tests/test_a.py::test_x", "tests/test_b.py::test_y"]


def file_rows(*pairs):
    return [{"path": p, "rank": n, "status": s} for n, (p, s) in enumerate(pairs, start=1)]


def test_id_rows(*pairs):
    return [{"id": i, "rank": n, "status": s} for n, (i, s) in enumerate(pairs, start=1)]


test_id_rows.__test__ = False  # a builder, not a test


def test_impact_precision_and_recall_by_hand():
    item = make_item(category="impact", impact=impact_task(GOLD_FILES, GOLD_TESTS))
    rec = impact_rec(
        file_rows(("f1.py", "known"), ("f2.py", "known"), ("x.py", "inferred")),
        test_id_rows(("tests/test_a.py::test_x", "known"), ("tests/test_a.py::test_z", "known"),
                     ("tests/test_c.py::test_q", "inferred"),
                     ("tests/test_edit.py::test_changed", "changed")),
        graph=True,
    )
    scores = impact_scores(item, rec)
    assert scores["impact_files_p@all"] == pytest.approx(2 / 3)
    assert scores["impact_files_r@all"] == pytest.approx(0.5)
    assert scores["impact_files_f1@all"] == pytest.approx(4 / 7)
    assert scores["impact_files_r@1"] == pytest.approx(0.25)
    assert scores["impact_files_p@1"] == 1.0 and scores["impact_files_f1@1"] == pytest.approx(0.4)
    assert scores["impact_files_known_p"] == 1.0 and scores["impact_files_known_r"] == 0.5
    assert scores["impact_tests_file_p@all"] == 0.5 and scores["impact_tests_file_r@all"] == 0.5
    assert scores["impact_tests_node_r@all"] == 0.5 and scores["impact_tests_node_r@1"] == 0.5
    assert scores["impact_tests_known_file_p"] == 1.0
    assert scores["impact_tests_known_file_r"] == 0.5


def test_baselines_without_a_graph_have_no_known_only_scores():
    item = make_item(category="impact", impact=impact_task(GOLD_FILES, GOLD_TESTS))
    scores = impact_scores(item, impact_rec(file_rows(("f1.py", "retrieved"))))
    assert "impact_files_known_p" not in scores and scores["impact_files_r@all"] == 0.25


def test_files_edited_by_the_diff_are_removed_from_gold():
    item = make_item(category="impact", impact=impact_task(["edited.py", "f1.py"]))
    rec = impact_rec(file_rows(("f1.py", "known")), mapping=[{"path": "edited.py"}])
    scores = impact_scores(item, rec)
    assert scores["impact_files_r@all"] == 1.0 and scores["gold_files_removed"] == 1.0


def test_a_failed_impact_prediction_has_no_precision_and_zero_recall():
    item = make_item(category="impact", impact=impact_task(GOLD_FILES, GOLD_TESTS))
    scores = impact_scores(item, {"status": "error", "timing": {}})
    assert scores["error"] == 1.0 and scores["impact_files_p@all"] is None
    assert scores["impact_files_r@all"] == 0.0 and scores["impact_files_f1@all"] == 0.0