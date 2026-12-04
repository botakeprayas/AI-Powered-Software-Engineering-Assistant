import pytest

from core.experiments.config import Rules, collect_environment, fingerprint
from services.llm_service import MockLLM


def test_the_default_rules_are_the_documented_ones():
    rules = Rules()
    assert (rules.temperature, rules.num_ctx, rules.evidence_slots, rules.seed_slots) == (
        0.0, 8192, 8, 5,
    )
    assert rules.to_dict()["seed"] == 1234


@pytest.mark.parametrize(
    "change",
    [
        {"temperature": -1.0}, {"num_ctx": 100}, {"seed_slots": 8}, {"seed_slots": 0},
        {"retrieval_depth": 5}, {"repeats": 0}, {"graph_depth": 4}, {"max_total_chars": 100},
    ],
)
def test_invalid_rules_are_rejected(change):
    with pytest.raises(ValueError):
        Rules(**change)


def test_the_fingerprint_is_stable_and_changes_with_any_rule():
    first = fingerprint({"rules": Rules().to_dict(), "x": 1})
    assert first == fingerprint({"x": 1, "rules": Rules().to_dict()}) and len(first) == 64
    assert fingerprint({"rules": Rules(seed=1).to_dict(), "x": 1}) != first
    assert fingerprint({"rules": Rules(evidence_slots=9).to_dict(), "x": 1}) != first


def test_environment_capture_records_versions_without_needing_ollama(tmp_path):
    env = collect_environment(tmp_path, MockLLM(), "hash-embedder")
    assert env["python"] and env["packages"]["numpy"] and env["cpu_count"]
    assert env["llm"] == {"provider": "mock", "model": "mock-model", "is_mock": True}
    assert env["embedding_model"] == "hash-embedder" and env["ollama"] == {}
    assert env["project_commit"] is None  # tmp_path is not a git repository