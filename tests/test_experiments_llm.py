from llm_stub import StubOllama, ok_reply
from bug_helpers import SequenceLLM

from core.experiments.llm import (
    MeasuredOllamaLLM,
    MeteredLLM,
    check_determinism,
    summarize_calls,
)
from services.llm_service import LLMConnectionError, MockLLM

MODEL = "qwen2.5-coder:7b"
STATS_BODY = {
    "message": {"role": "assistant", "content": "hello"}, "done": True, "done_reason": "stop",
    "prompt_eval_count": 11, "eval_count": 7, "total_duration": 2_000_000_000,
    "load_duration": 500_000_000,
}


def measured(url, **kwargs):
    return MeasuredOllamaLLM(base_url=url, model=MODEL, sleep=lambda seconds: None, **kwargs)


def test_seed_temperature_and_context_are_sent_and_timings_are_kept():
    with StubOllama([(200, STATS_BODY, 0)]) as stub:
        llm = measured(stub.url, seed=1234)
        text = llm.generate("q", system="s", temperature=0.0, max_tokens=50).text
    assert text == "hello"
    assert stub.chat_requests[0]["options"] == {
        "temperature": 0.0, "num_ctx": 8192, "num_predict": 50, "seed": 1234,
    }
    assert llm.last_stats == {
        "prompt_tokens": 11, "completion_tokens": 7, "llm_seconds": 2.0, "load_seconds": 0.5,
    }


def test_no_seed_means_no_seed_option_and_missing_stats_are_none():
    with StubOllama([ok_reply("hi")]) as stub:
        llm = measured(stub.url)
        llm.generate("q", temperature=0.0)
    assert "seed" not in stub.chat_requests[0]["options"]
    assert llm.last_stats == {
        "prompt_tokens": None, "completion_tokens": None, "llm_seconds": None,
        "load_seconds": None,
    }


def test_a_temporary_server_error_is_retried():
    with StubOllama([(500, {"error": "boom"}, 0), (200, STATS_BODY, 0)]) as stub:
        assert measured(stub.url, seed=1).generate("q").text == "hello"
    assert len(stub.chat_requests) == 2


def test_server_info_never_raises_and_reports_the_seed():
    with StubOllama(tags=[MODEL]) as stub:
        info = measured(stub.url, seed=7).server_info()
    assert info["seed"] == 7 and info["num_ctx"] == 8192 and info["version"] is None


def test_the_meter_records_every_call_with_its_options_and_drains():
    meter = MeteredLLM(MockLLM())
    meter.generate("hello there", system="rules", temperature=0.0, max_tokens=33)
    meter.generate("again", temperature=0.0, max_tokens=33)
    first, second = meter.drain()
    assert meter.drain() == []
    assert (first.ok, first.prompt_chars, first.options["max_tokens"]) == (True, 16, 33)
    assert first.response_chars > 0 and first.prompt_tokens is None and second.prompt_chars == 5
    assert meter.is_mock and meter.provider == "mock" and meter.server_info() == {}


def test_a_failed_call_is_recorded_and_re_raised():
    meter = MeteredLLM(MockLLM(error=LLMConnectionError("Cannot reach Ollama")))
    try:
        meter.generate("q")
    except LLMConnectionError:
        pass
    else:
        raise AssertionError("the error should propagate")
    (call,) = meter.drain()
    assert call.ok is False and "Cannot reach Ollama" in call.error


def test_the_meter_picks_up_ollamas_own_timings():
    with StubOllama([(200, STATS_BODY, 0)]) as stub:
        meter = MeteredLLM(measured(stub.url, seed=1))
        meter.generate("q", temperature=0.0)
    (call,) = meter.drain()
    assert (call.prompt_tokens, call.completion_tokens, call.llm_seconds) == (11, 7, 2.0)
    total = summarize_calls([call, call])
    assert total["n_calls"] == 2 and total["prompt_tokens"] == 22 and total["all_timed"]
    assert summarize_calls([])["prompt_tokens"] is None


def test_the_determinism_check_tells_identical_from_different_output():
    assert check_determinism(MockLLM(), "hello")["identical"] is True
    varying = check_determinism(SequenceLLM(["first answer", "second answer"]), "hello")
    assert varying["identical"] is False and varying["runs"] == 2