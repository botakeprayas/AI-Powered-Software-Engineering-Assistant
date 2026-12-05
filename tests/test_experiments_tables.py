import pytest
from experiments_report_helpers import comp, fake_analysis

from core.experiments.report import primary_lines
from core.experiments.tables import (
    comparison_rows,
    cost_rows,
    direction,
    fmt_entry,
    md_table,
    outcome_counts,
    summary_rows,
    verdict,
    write_table,
)


@pytest.mark.parametrize(
    ("metric", "expected"),
    [("recall@5", 1), ("human_correct", 1), ("impact_files_r@5", 1), ("fact_coverage", 1),
     ("wall_seconds", -1), ("false_abstain", -1), ("final_unsupported_claim_rate", -1),
     ("answered", 0), ("some_new_metric", 0)],
)
def test_the_direction_of_a_metric(metric, expected):
    assert direction(metric) == expected


def test_verdicts_follow_the_interval_and_the_direction_of_the_metric():
    assert verdict(comp()) == "improvement"
    assert verdict(comp(diff=-0.2, low=-0.3, high=-0.1)) == "regression"
    assert verdict(comp(metric="wall_seconds", diff=1.5, low=1.0, high=2.0)) == "regression"
    assert verdict(comp(metric="wall_seconds", diff=-1.5, low=-2.0, high=-1.0)) == "improvement"
    assert verdict(comp(metric="answered")) == "difference (direction not judged)"
    assert verdict(comp(excludes=False, low=-0.1, high=0.3)) == "no clear difference"
    assert verdict(comp(n=1, low=None, high=None, excludes=False)) == "too few items"


def test_win_and_loss_counts_are_in_better_and_worse_terms():
    mixed = comp(wins=("a",), losses=("b", "c"), ties=1)
    assert outcome_counts(mixed) == ("better", 1, "worse", 2, 1)
    slow = comp(metric="wall_seconds", wins=("a",), losses=("b", "c"), ties=1)
    assert outcome_counts(slow) == ("better", 2, "worse", 1, 1)
    assert outcome_counts(comp(metric="answered"))[0] == "higher"


def test_tables_escape_cells_and_show_missing_values_as_a_dash(tmp_path):
    text = md_table(["a", "b"], [["x|y", None]])
    assert text.splitlines()[2] == "| x\\|y | - |"
    assert fmt_entry(None) == "-"
    assert fmt_entry({"mean": 0.5, "low": None, "high": None, "n": 1}) == "0.50 (n=1)"
    assert fmt_entry({"mean": 0.5, "low": 0.25, "high": 0.75, "n": 8}) == "0.50 [0.25-0.75] (n=8)"
    write_table(tmp_path, "t", ["a"], [[1]])
    assert (tmp_path / "t.md").exists() and (tmp_path / "t.csv").exists()


def test_the_summary_and_cost_tables_come_from_the_analysis():
    header, rows = summary_rows(fake_analysis(), "multi_file")
    assert header == ["system", "fact_coverage", "recall@5"]
    assert rows[0] == ["B2", "0.40 [0.30-0.70] (n=8)", "0.50 (n=1)"] and rows[1][2] == "-"
    header, rows = cost_rows(fake_analysis())
    assert rows[0][1] == "2.00 / 4.00 (n=3)" and header[0] == "system"


def test_primary_and_exploratory_comparisons_are_separate_tables():
    analysis = fake_analysis([comp(primary=True), comp(metric="mrr")])
    assert len(comparison_rows(analysis, True)[1]) == 1
    assert comparison_rows(analysis, False)[1][0][1] == "mrr"


def test_the_report_never_says_improvement_for_an_interval_that_includes_zero():
    analysis = fake_analysis([comp(primary=True, excludes=False, low=-0.1, high=0.3)])
    lines = " ".join(primary_lines(analysis))
    assert "no clear difference" in lines and "improvement" not in lines
    assert "not computed" in lines  # the other three primary comparisons have no data