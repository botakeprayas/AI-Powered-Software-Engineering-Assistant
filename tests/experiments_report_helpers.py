"""Fixture builders for the report tests. The numbers are fixtures, never results."""

from __future__ import annotations


def comp(metric="fact_coverage", n=10, low=0.1, high=0.3, diff=0.2, excludes=True,
         wins=("a",), losses=(), ties=0, primary=False, first="B4", second="B2",
         group="multi_file") -> dict:
    return {"first": first, "second": second, "metric": metric, "group": group,
            "primary": primary, "n": n, "mean_first": 0.6, "mean_second": 0.4,
            "mean_difference": diff, "low": low, "high": high, "excludes_zero": excludes,
            "wins": list(wins), "losses": list(losses), "ties": ties}


def entry(mean=0.5, low=0.3, high=0.7, n=8) -> dict:
    return {"mean": mean, "low": low, "high": high, "n": n}


def fake_analysis(comparisons=()) -> dict:
    return {
        "run": {"systems": ["B2", "B4"], "rules": {"seed": 1}, "ollama": None},
        "summary": {
            "B2": {"multi_file": {"fact_coverage": entry(0.4),
                                  "recall@5": entry(0.5, None, None, 1)}},
            "B4": {"multi_file": {"fact_coverage": entry(0.6)}},
        },
        "comparisons": list(comparisons),
        "cost": {"B2": {"all": {"wall_seconds": {"n": 3, "median": 2.0, "p90": 4.0},
                                "prompt_tokens": {"n": 3, "median": 900.0, "p90": 1000.0}}},
                 "B4": {"all": {"wall_seconds": {"n": 3, "median": 3.0, "p90": 6.0},
                                "prompt_tokens": {"n": 3, "median": 1200.0, "p90": 1300.0}}}},
        "per_item": [], "resources": {}, "testexec": None, "audit": None,
    }