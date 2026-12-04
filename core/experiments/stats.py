"""Statistics for the Phase 9 experiments (numpy only). Deterministic for a fixed seed."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import numpy as np

CHUNK = 1000
TIE_TOLERANCE = 1e-9


def _interval(point: float, samples: np.ndarray, confidence: float, n: int) -> dict:
    """A bootstrap interval. With fewer than 2 items there is no spread to estimate."""
    if n < 2 or samples.size == 0:
        return {"mean": point, "low": None, "high": None, "n": n}
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(samples, [100 * alpha, 100 * (1 - alpha)])
    return {"mean": point, "low": float(low), "high": float(high), "n": n}


def _resample_means(data: np.ndarray, rng: np.random.Generator, resamples: int) -> np.ndarray:
    parts = []
    done = 0
    while done < resamples:
        size = min(CHUNK, resamples - done)
        indexes = rng.integers(0, data.size, size=(size, data.size))
        parts.append(data[indexes].mean(axis=1))
        done += size
    return np.concatenate(parts)


def bootstrap_mean(
    values: Iterable[float | None], seed: int = 0, resamples: int = 10_000,
    confidence: float = 0.95,
) -> dict | None:
    """Mean and percentile bootstrap interval over items. None values are skipped."""
    data = np.asarray([v for v in values if v is not None], dtype=float)
    if data.size == 0:
        return None
    rng = np.random.default_rng(seed)
    means = _resample_means(data, rng, resamples)
    return _interval(float(data.mean()), means, confidence, int(data.size))


def bootstrap_ratio(
    numerators: Iterable[float], denominators: Iterable[float], seed: int = 0,
    resamples: int = 10_000, confidence: float = 0.95,
) -> dict | None:
    """sum(numerators) / sum(denominators), with items (clusters) resampled as a whole."""
    num = np.asarray(list(numerators), dtype=float)
    den = np.asarray(list(denominators), dtype=float)
    if num.size == 0 or den.sum() <= 0:
        return None
    rng = np.random.default_rng(seed)
    ratios = []
    done = 0
    while done < resamples:
        size = min(CHUNK, resamples - done)
        indexes = rng.integers(0, num.size, size=(size, num.size))
        top = num[indexes].sum(axis=1)
        bottom = den[indexes].sum(axis=1)
        usable = bottom > 0
        ratios.append(top[usable] / bottom[usable])
        done += size
    point = float(num.sum() / den.sum())
    return _interval(point, np.concatenate(ratios), confidence, int(num.size))


def paired_comparison(
    first: Mapping[str, float | None], second: Mapping[str, float | None], seed: int = 0,
    resamples: int = 10_000, confidence: float = 0.95,
) -> dict | None:
    """Per-item differences first - second over the items both systems have a value for."""
    keys = sorted(k for k, v in first.items() if v is not None and second.get(k) is not None)
    if not keys:
        return None
    diffs = [first[k] - second[k] for k in keys]
    wins = [k for k, d in zip(keys, diffs, strict=True) if d > TIE_TOLERANCE]
    losses = [k for k, d in zip(keys, diffs, strict=True) if d < -TIE_TOLERANCE]
    interval = bootstrap_mean(diffs, seed, resamples, confidence)
    low, high = interval["low"], interval["high"]
    return {
        "n": len(keys),
        "mean_first": sum(first[k] for k in keys) / len(keys),
        "mean_second": sum(second[k] for k in keys) / len(keys),
        "mean_difference": interval["mean"], "low": low, "high": high,
        "excludes_zero": low is not None and (low > 0 or high < 0),
        "wins": wins, "losses": losses, "ties": len(keys) - len(wins) - len(losses),
    }


def wilson_interval(successes: int, total: int, z: float = 1.96) -> dict | None:
    """Wilson score interval for a proportion. Treats the items as independent, which
    claims from the same question are not, so it is optimistic for audit samples."""
    if total <= 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return {"rate": p, "low": max(0.0, centre - half), "high": min(1.0, centre + half), "n": total}


def describe(values: Iterable[float | None]) -> dict | None:
    """n, mean, median, p90 (linear interpolation), min and max."""
    data = np.asarray([v for v in values if v is not None], dtype=float)
    if data.size == 0:
        return None
    return {
        "n": int(data.size), "mean": float(data.mean()), "median": float(np.median(data)),
        "p90": float(np.percentile(data, 90)), "min": float(data.min()), "max": float(data.max()),
    }