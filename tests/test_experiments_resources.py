from core.experiments.resources import (
    MB,
    ResourceSampler,
    SampledMeteredLLM,
    gpu_stats,
    ollama_rss_bytes,
    parse_nvidia_smi,
    parse_tasklist_csv,
    python_rss_bytes,
)
from services.llm_service import MockLLM

TASKLIST = (
    '"ollama.exe","1234","Console","1","123,456 K"\n'
    '"ollama app.exe","77","Console","1","20,000 K"\n'
    '"python.exe","99","Console","1","5 K"\n'
    '"broken line"\n'
    '"x.exe","notapid","Console","1","10 K"\n'
)


def test_the_tasklist_output_is_parsed_into_bytes():
    rows = parse_tasklist_csv(TASKLIST)
    assert rows == [
        ("ollama.exe", 1234, 123_456 * 1024),
        ("ollama app.exe", 77, 20_000 * 1024),
        ("python.exe", 99, 5 * 1024),
    ]
    assert parse_tasklist_csv("") == []


def test_nvidia_smi_output_is_parsed_and_garbage_gives_none():
    assert parse_nvidia_smi("8192, 35\n4096, 80\n") == (12288.0, 80.0)
    assert parse_nvidia_smi("No devices were found") is None
    assert parse_nvidia_smi("") is None


def test_the_sampler_reports_peaks_and_ignores_failing_probes():
    readings = iter([50 * MB, 100 * MB, 70 * MB])

    def failing_probe():
        raise RuntimeError("probe broke")

    sampler = ResourceSampler(
        python_rss=lambda: next(readings), ollama_rss=failing_probe, gpu=lambda: (1000.0, 40.0)
    )
    for _ in range(3):
        sampler.sample_once()
    summary = sampler.summary()
    assert summary["samples"] == 3 and summary["peak_python_rss_mb"] == 100.0
    assert summary["peak_ollama_rss_mb"] is None and summary["peak_gpu_mem_mib"] == 1000.0
    assert summary["mean_gpu_util_pct"] == 40.0 and "GPU time is not measured" in summary["note"]


def test_a_missing_gpu_tool_gives_none_not_zero():
    sampler = ResourceSampler(python_rss=lambda: MB, ollama_rss=lambda: None, gpu=lambda: None)
    sampler.sample_once()
    summary = sampler.summary()
    assert summary["peak_gpu_mem_mib"] is None and summary["mean_gpu_util_pct"] is None


def test_the_probes_return_numbers_or_none_and_never_raise():
    for value in (python_rss_bytes(), ollama_rss_bytes()):
        assert value is None or value > 0
    stats = gpu_stats()
    assert stats is None or len(stats) == 2


def test_the_sampling_wrapper_stores_a_resource_summary_with_each_call():
    def factory():
        return ResourceSampler(interval=0.05, python_rss=lambda: MB, ollama_rss=lambda: None,
                               gpu=lambda: None)

    meter = SampledMeteredLLM(MockLLM(), factory)
    meter.generate("hello", temperature=0.0)
    (call,) = meter.drain()
    resources = call.options["resources"]
    assert resources["samples"] >= 1 and resources["peak_python_rss_mb"] == 1.0