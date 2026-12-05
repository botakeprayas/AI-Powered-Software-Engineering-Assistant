import dataclasses
import json

import pytest
from experiments_run_helpers import KNOWN_TESTS, make_world, plan_for, save
from memory_service_helpers import HashEmbedder

from core.experiments import runner
from core.experiments.benchmark import load_benchmark
from core.experiments.config import Rules
from core.experiments.llm import MeteredLLM
from core.experiments.runner import RunConfigMismatch, RunRefused, read_run, run_experiment
from services.llm_service import LLMConnectionError, MockLLM


class NotMock(MeteredLLM):
    """A fake that reports itself as a real provider, so the test-split lock applies."""

    @property
    def is_mock(self) -> bool:
        return False


class Interrupted(MockLLM):
    """MOCK that raises KeyboardInterrupt after a number of calls (to test resuming)."""

    def __init__(self, after: int) -> None:
        super().__init__()
        self._after = after

    def generate(self, prompt, **kwargs):
        if self.calls >= self._after:
            raise KeyboardInterrupt
        return super().generate(prompt, **kwargs)


def run(world, llm=None, plan=None, out=None, resume=None):
    return run_experiment(
        plan or plan_for(world), llm or MockLLM(), HashEmbedder(),
        out or world.tmp / "results", resume=resume,
    )


def split(summary):
    header, rows = read_run(summary.run_dir / "run.jsonl")
    answers = [r for r in rows if r["type"] == "answer"]
    impacts = [r for r in rows if r["type"] == "impact"]
    return header, answers, impacts, rows


def test_a_full_run_logs_identical_questions_rules_and_every_llm_call(tmp_path):
    world = make_world(tmp_path)
    llm = MockLLM()
    summary = run(world, llm)
    header, answers, impacts, rows = split(summary)
    assert header["fingerprint"] == summary.fingerprint and header["mock"] is True
    assert header["systems"] == ["B1", "B2", "B3", "B4"] and header["rules"] == Rules().to_dict()
    assert header["benchmark"]["file_sha256"] and header["environment"]["python"]
    assert len(answers) == 16 and len(impacts) == 4 and summary.written == 20
    for item in {r["item"] for r in answers + impacts}:
        hashes = {r["question_sha256"] for r in answers + impacts if r["item"] == item}
        assert len(hashes) == 1
    calls = sum(len(r["llm"]["calls"]) for r in answers)
    assert calls == llm.calls and calls > 0  # no hidden LLM calls
    assert all(r["llm"] is None for r in impacts)
    assert all(r["timing"]["wall_seconds"] > 0 for r in answers + impacts)
    kinds = [r["type"] for r in rows if r["type"] in ("repo_index", "footer")]
    assert kinds == ["repo_index", "footer"]
    assert (summary.run_dir / "benchmark.json").exists() and summary.internal_errors == 0


def test_the_graph_system_finds_the_dependents_known_by_hand(tmp_path):
    world = make_world(tmp_path)
    _, _, impacts, _ = split(run(world))
    by_system = {r["system"]: r for r in impacts}
    b4 = by_system["B4"]
    assert b4["method"] == "phase7_graph" and b4["changed_units"][0]["qualname"] == "apply_tax"
    known = sorted(f["path"] for f in b4["files"] if f["status"] == "known")
    assert known == ["app.py", "pricing/invoice.py", "shop/checkout.py"]
    assert {t["id"] for t in b4["tests"] if t["status"] == "known"} == set(KNOWN_TESTS)
    assert "pricing/rates.py" not in {f["path"] for f in b4["files"]}
    for name in ("B1", "B2", "B3"):
        base = by_system[name]
        paths = [f["path"] for f in base["files"]]
        assert base["method"] == "retrieval" and paths
        assert "pricing/rates.py" not in paths and not any(p.startswith("tests/") for p in paths)
        assert {f["status"] for f in base["files"]} == {"retrieved"}
        assert [f["rank"] for f in base["files"]] == list(range(1, len(paths) + 1))
        assert all("::test" in t["id"] for t in base["tests"])
        assert base["changed_units"] == b4["changed_units"]  # the same diff mapping for everyone


def test_llm_failures_are_recorded_and_the_run_continues(tmp_path):
    world = make_world(tmp_path)
    summary = run(world, MockLLM(error=LLMConnectionError("Cannot reach Ollama")))
    _, answers, impacts, _ = split(summary)
    assert len(answers) == 16 and all(r["status"] == "error" for r in answers)
    assert all("Cannot reach Ollama" in r["error"] for r in answers)
    assert summary.llm_errors == 16 and len(impacts) == 4 and impacts[0]["files"] is not None


def test_an_internal_error_is_recorded_and_the_run_continues(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    real = runner.answer_item

    def flaky(spec, *args, **kwargs):
        if spec.name == "B2":
            raise RuntimeError("boom")
        return real(spec, *args, **kwargs)

    monkeypatch.setattr(runner, "answer_item", flaky)
    summary = run(world)
    _, answers, impacts, _ = split(summary)
    b2 = [r for r in answers if r["system"] == "B2"]
    assert len(b2) == 4 and summary.internal_errors == 4
    assert all(r["internal_error"] and "RuntimeError: boom" in r["error"] for r in b2)
    assert len(answers) == 16 and len(impacts) == 4


def test_an_interrupted_run_is_resumed_without_repeating_or_losing_work(tmp_path):
    world = make_world(tmp_path)
    out = tmp_path / "results"
    with pytest.raises(KeyboardInterrupt):
        run(world, Interrupted(after=6), out=out)
    (run_dir,) = list(out.iterdir())
    _, before = read_run(run_dir / "run.jsonl")
    done = [r for r in before if r["type"] in ("answer", "impact")]
    assert len(done) == 6
    llm = MockLLM()
    summary = run(world, llm, out=out, resume=run_dir)
    _, answers, impacts, rows = split(summary)
    keys = [(r["type"], r["item"], r["system"], r["repeat"]) for r in answers + impacts]
    assert len(keys) == len(set(keys)) == 20
    assert summary.skipped == 6 and summary.written == 14
    assert sum(len(r["llm"]["calls"]) for r in answers) == llm.calls + 6
    assert rows[-1]["type"] == "footer"


def test_resuming_with_a_different_configuration_is_refused(tmp_path):
    world = make_world(tmp_path)
    summary = run(world)
    other = plan_for(world, rules=dataclasses.replace(world.rules, seed=99))
    with pytest.raises(RunConfigMismatch):
        run(world, plan=other, out=tmp_path / "results", resume=summary.run_dir)
    with pytest.raises(RunRefused, match="not a run folder"):
        run(world, out=tmp_path / "results", resume=tmp_path / "nowhere")


def test_unverified_gold_is_refused_unless_explicitly_allowed_for_development(tmp_path):
    world = make_world(tmp_path)
    world.data["items"][0]["label"]["verified"] = False
    save(world)
    with pytest.raises(RunRefused, match="not verified"):
        run(world)
    summary = run(world, plan=plan_for(world, allow_unverified=True))
    assert split(summary)[0]["labels_verified"] is False


def test_a_changed_repository_is_refused(tmp_path):
    world = make_world(tmp_path)
    extra = world.root / "tools" / "extra.py"
    extra.write_text("def extra():\n    return 1\n", encoding="utf-8")
    with pytest.raises(RunRefused, match="tree digest differs"):
        run(world)


@pytest.mark.parametrize(
    ("change", "message"),
    [({"systems": ("B9",)}, "unknown system"), ({"item_ids": ("nope",)}, "no questions")],
)
def test_nonsense_plans_are_refused(tmp_path, change, message):
    world = make_world(tmp_path)
    with pytest.raises(RunRefused, match=message):
        run(world, plan=plan_for(world, **change))


def test_the_test_split_is_locked_and_runs_once(tmp_path):
    world = make_world(tmp_path)
    world.data["items"][3]["split"] = "test"  # the impact item
    save(world)
    out = tmp_path / "results"

    def real_run(plan):
        return run(world, NotMock(MockLLM()), plan=plan, out=out)

    with pytest.raises(RunRefused, match="expect-test-digest"):
        real_run(plan_for(world, split="test"))
    digest = load_benchmark(world.path).benchmark.digests["test"]
    wrong = plan_for(world, split="test", expect_test_digest="0" * 64)
    with pytest.raises(RunRefused, match="changed since"):
        real_run(wrong)
    good = plan_for(world, split="test", expect_test_digest=digest)
    first = real_run(good)
    assert first.written == 4
    assert json.loads((out / "test_split_ledger.json").read_text())[digest]
    with pytest.raises(RunRefused, match="already been run"):
        real_run(good)
    again = dataclasses.replace(good, allow_repeat_test=True)
    assert real_run(again).written == 4