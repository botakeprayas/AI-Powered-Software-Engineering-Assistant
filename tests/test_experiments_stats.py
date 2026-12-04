import pytest

from core.experiments.stats import (
    bootstrap_mean,
    bootstrap_ratio,
    describe,
    paired_comparison,
    wilson_interval,
)


def test_bootstrap_mean_is_deterministic_and_skips_missing_values():
    values = [1.0, 0.0, 1.0, 1.0, None, 0.0]
    first = bootstrap_mean(values, seed=3, resamples=500)
    assert first == bootstrap_mean(values, seed=3, resamples=500)
    assert first["n"] == 5 and first["mean"] == pytest.approx(0.6)
    assert first["low"] <= first["mean"] <= first["high"]


def test_a_different_seed_gives_a_different_interval_for_continuous_data():
    values = [0.11, 0.93, 0.42, 0.77, 0.31, 0.58, 0.64]
    one = bootstrap_mean(values, seed=1, resamples=1000)
    two = bootstrap_mean(values, seed=2, resamples=1000)
    assert one["mean"] == two["mean"] and (one["low"], one["high"]) != (two["low"], two["high"])


def test_bootstrap_mean_edge_cases():
    assert bootstrap_mean([]) is None and bootstrap_mean([None, None]) is None
    assert bootstrap_mean([0.5]) == {"mean": 0.5, "low": None, "high": None, "n": 1}
    constant = bootstrap_mean([2.0] * 6, resamples=200)
    assert constant["low"] == constant["high"] == 2.0


def test_bootstrap_ratio_pools_claims_and_resamples_whole_items():
    ratio = bootstrap_ratio([1, 0, 3], [2, 2, 4], seed=1, resamples=300)
    assert ratio["mean"] == pytest.approx(0.5) and ratio["n"] == 3
    assert bootstrap_ratio([], []) is None and bootstrap_ratio([0, 0], [0, 0]) is None


def test_paired_comparison_counts_wins_losses_and_ties_over_shared_items():
    first = {"a": 1.0, "b": 1.0, "c": 0.0}
    second = {"a": 0.0, "b": 1.0, "c": 1.0, "d": 1.0}
    result = paired_comparison(first, second, seed=1, resamples=300)
    assert result["n"] == 3 and result["wins"] == ["a"] and result["losses"] == ["c"]
    assert result["ties"] == 1 and result["mean_difference"] == pytest.approx(0.0)
    assert result["mean_first"] == pytest.approx(2 / 3)
    assert result["excludes_zero"] is False


def test_a_consistent_win_excludes_zero_but_one_item_never_does():
    first = {f"q{i}": 1.0 for i in range(20)}
    second = {f"q{i}": 0.0 for i in range(20)}
    big = paired_comparison(first, second, seed=1, resamples=300)
    assert big["excludes_zero"] is True and big["low"] == big["high"] == 1.0
    one = paired_comparison({"x": 1.0}, {"x": 0.0}, seed=1, resamples=300)
    assert one["excludes_zero"] is False and one["low"] is None


def test_missing_values_are_skipped_not_counted_as_zero():
    result = paired_comparison({"a": None, "b": 1.0}, {"a": 1.0, "b": 0.0}, seed=1, resamples=100)
    assert result["n"] == 1 and result["wins"] == ["b"]
    assert paired_comparison({"a": None}, {"a": 1.0}) is None


def test_wilson_interval():
    assert wilson_interval(0, 0) is None
    half = wilson_interval(5, 10)
    assert half["rate"] == 0.5 and half["low"] < 0.5 < half["high"] and half["n"] == 10
    zero = wilson_interval(0, 10)
    assert zero["low"] == pytest.approx(0.0, abs=1e-12) and 0.27 < zero["high"] < 0.29


def test_describe_reports_median_and_p90_not_only_the_mean():
    summary = describe([2, 3, 3, 4, 30, None])
    assert summary["n"] == 5 and summary["mean"] == pytest.approx(8.4)
    assert summary["median"] == 3 and summary["p90"] == pytest.approx(19.6)
    assert (summary["min"], summary["max"]) == (2, 30) and describe([None]) is None