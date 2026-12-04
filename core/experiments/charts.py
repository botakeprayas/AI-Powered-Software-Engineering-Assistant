"""Charts for the Phase 9 report (matplotlib object API: no window and no backend setup).
A chart with nothing to draw returns None."""

from __future__ import annotations

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Patch

from core.experiments.tables import direction, verdict

PALETTE = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00")
VERDICT_COLORS = {"improvement": "#009E73", "regression": "#D55E00"}


def metric_bars(analysis: dict, group: str, metrics, title: str = "") -> Figure | None:
    """Bars of mean per system for 0-1 metrics, with 95% bootstrap intervals where defined."""
    systems = analysis["run"]["systems"]
    summary = analysis["summary"]
    present = [m for m in metrics
               if any(summary.get(s, {}).get(group, {}).get(m) for s in systems)]
    if not present:
        return None
    fig = Figure(figsize=(max(6.0, 1.7 * len(present) + 2.0), 4.2), dpi=100, facecolor="white")
    ax = fig.add_subplot(111)
    width = 0.8 / len(systems)
    for i, system in enumerate(systems):
        color = PALETTE[i % len(PALETTE)]
        for j, metric in enumerate(present):
            entry = summary.get(system, {}).get(group, {}).get(metric)
            x = j + (i - (len(systems) - 1) / 2) * width
            if entry is None:
                ax.text(x, 0.02, "n/a", ha="center", fontsize=6, rotation=90)
                continue
            ax.bar(x, entry["mean"], width * 0.9, color=color)
            if entry.get("low") is not None:
                ax.errorbar([x], [entry["mean"]], fmt="none", ecolor="black", capsize=2,
                            yerr=[[entry["mean"] - entry["low"]], [entry["high"] - entry["mean"]]])
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels(present, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("mean (whiskers: 95% bootstrap interval)")
    ax.set_title(title or group, fontsize=10)
    handles = [Patch(color=PALETTE[i % len(PALETTE)], label=s) for i, s in enumerate(systems)]
    ax.legend(handles=handles, fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def difference_plot(
    analysis: dict, primary_only: bool = False, max_rows: int = 30
) -> Figure | None:
    """Paired differences (first minus second) with 95% intervals. Positive means the first
    system's value is higher, which is only 'better' for higher-is-better metrics."""
    comps = [c for c in analysis["comparisons"]
             if c["low"] is not None and (c["primary"] or not primary_only)][:max_rows]
    if not comps:
        return None
    fig = Figure(figsize=(8.0, max(2.5, 0.38 * len(comps) + 1.4)), dpi=100, facecolor="white")
    ax = fig.add_subplot(111)
    for row, c in enumerate(comps):
        color = VERDICT_COLORS.get(verdict(c), "#777777")
        ax.hlines(row, c["low"], c["high"], color=color, linewidth=2)
        ax.plot([c["mean_difference"]], [row], "o", color=color)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels([f"{'*' if c['primary'] else ''}{c['first']}-{c['second']}: "
                        f"{c['metric']} [{c['group']}]" for c in comps], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(
        "paired difference (first minus second); green = improvement, orange = regression, "
        "gray = no clear difference; * = primary",
        fontsize=7,
    )
    fig.tight_layout()
    return fig


def cost_bars(analysis: dict) -> Figure | None:
    systems = analysis["run"]["systems"]
    data = {s: analysis["cost"].get(s, {}).get("all", {}) for s in systems}
    if not any(d.get("wall_seconds") for d in data.values()):
        return None
    fig = Figure(figsize=(9.0, 3.8), dpi=100, facecolor="white")
    panels = (("wall_seconds", "median wall seconds per item (dot: p90)"),
              ("prompt_tokens", "median prompt tokens per item"))
    for index, (metric, label) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 2, index)
        for i, system in enumerate(systems):
            d = data[system].get(metric)
            if not d:
                continue
            ax.bar(i, d["median"], color=PALETTE[i % len(PALETTE)])
            if metric == "wall_seconds":
                ax.plot([i], [d["p90"]], "ko", markersize=4)
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels(systems)
        ax.set_title(label, fontsize=9)
    fig.tight_layout()
    return fig


def save_figure(fig: Figure, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, format="png", dpi=120)
    return target


__all__ = ["cost_bars", "difference_plot", "direction", "metric_bars", "save_figure"]