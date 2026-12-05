from experiments_report_helpers import comp, fake_analysis
from matplotlib.figure import Figure

from core.experiments.charts import cost_bars, difference_plot, metric_bars, save_figure


def test_bar_charts_are_figures_and_missing_metrics_give_none():
    analysis = fake_analysis()
    fig = metric_bars(analysis, "multi_file", ("fact_coverage", "recall@5"), "title")
    assert isinstance(fig, Figure) and len(fig.axes) == 1
    assert metric_bars(analysis, "multi_file", ("nope",)) is None
    assert metric_bars(analysis, "impact", ("fact_coverage",)) is None


def test_the_difference_plot_needs_intervals():
    assert difference_plot(fake_analysis()) is None
    assert difference_plot(fake_analysis([comp(n=1, low=None, high=None)])) is None
    fig = difference_plot(fake_analysis([comp(primary=True), comp(metric="wall_seconds")]))
    assert isinstance(fig, Figure)
    both = fake_analysis([comp(), comp(primary=True)])
    assert difference_plot(both, primary_only=True) is not None


def test_the_cost_chart_and_saving_a_png(tmp_path):
    assert cost_bars({"run": {"systems": ["B2"]}, "cost": {}}) is None
    fig = cost_bars(fake_analysis())
    path = save_figure(fig, tmp_path / "sub" / "cost.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"