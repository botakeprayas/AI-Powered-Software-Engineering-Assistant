import pytest
from bug_helpers import SequenceLLM
from experiments_run_helpers import make_world
from memory_service_helpers import HashEmbedder

from core.chat.qa import TRUNCATION_MARKER
from core.experiments.benchmark import load_benchmark
from core.experiments.config import Rules
from core.experiments.llm import MeteredLLM
from core.experiments.repos import build_repo_context
from core.experiments.systems import SYSTEMS, answer_item, build_evidence, question_text
from services.llm_service import LLMConnectionError

ABSTAIN = (
    "STATUS: INSUFFICIENT_EVIDENCE\nFACTS:\n- none\nINFERENCES:\n- none\n"
    "UNKNOWNS:\n- nothing is shown"
)
UNSUPPORTED = (
    "STATUS: ANSWERED\nFACTS:\n- `refund_all_orders` is called by `send_email_report` [E1]\n"
    "INFERENCES:\n- none\nUNKNOWNS:\n- none"
)
DEBUG_ANSWER = (
    "STATUS: ANSWERED\nFACTS:\n- The failing code is shown [E1]\n"
    "INFERENCES:\n- Hypothesis: the rounding is wrong [E1]\nUNKNOWNS:\n- none"
)
TEST_OK = (
    "FILE: tests/test_regression_x.py\n```python\nfrom pricing.rates import apply_tax\n\n\n"
    "def test_x():\n    apply_tax(1)\n```\n"
)


@pytest.fixture
def setup(tmp_path):
    world = make_world(tmp_path)
    bench = load_benchmark(world.path).benchmark
    repo = build_repo_context("imp", world.root, HashEmbedder(), tmp_path / "work")
    yield world, bench, repo
    repo.close()


def run(spec, item, repo, replies, rules=None, errors=None, question=None):
    fake = SequenceLLM(replies, errors=errors)
    rules = rules or Rules()
    llm = MeteredLLM(fake)
    out = answer_item(SYSTEMS[spec], item, question or item.question, repo, rules, llm)
    return out, fake


def test_evidence_respects_slots_characters_and_truncation(setup):
    _, _, repo = setup
    results = repo.engine.search("tax amount", mode="hybrid", top_k=10)
    rules = Rules(evidence_slots=3, seed_slots=2, max_code_chars=40, max_total_chars=500)
    evidence = build_evidence(results, 3, rules)
    assert 1 <= len(evidence) <= 3 and [e.id for e in evidence][0] == "E1"
    assert all(len(e.code) <= 40 + len(TRUNCATION_MARKER) for e in evidence)
    assert any(e.code_truncated for e in evidence)
    tiny = Rules(evidence_slots=3, seed_slots=2, max_code_chars=40, max_total_chars=40)
    assert len(build_evidence(results, 3, tiny)) == 1


def test_a_debugging_question_carries_its_traceback_up_to_the_limit(setup):
    world, bench, _ = setup
    text = question_text(bench.item("q005"), world.base, Rules())
    assert text.startswith("Why does the tax step") and "ZeroDivisionError" in text
    short = question_text(bench.item("q005"), world.base, Rules(traceback_chars=20))
    assert len(short) < len(text)
    plain = question_text(bench.item("q001"), world.base, Rules())
    assert plain == bench.item("q001").question


def test_every_system_uses_its_own_retrieval_mode(setup):
    _, bench, repo = setup
    item = bench.item("q001")
    outs = {n: run(n, item, repo, [ABSTAIN])[0] for n in ("B1", "B2", "B3")}
    keyword = outs["B1"]["retrieved"]
    assert all(r["semantic_score"] is None and r["keyword_rank"] for r in keyword)
    semantic = outs["B2"]["retrieved"]
    assert all(r["semantic_score"] is not None and r["keyword_rank"] is None for r in semantic)
    hybrid = outs["B3"]["retrieved"]
    assert any(r["keyword_rank"] and r["semantic_score"] is not None for r in hybrid)


def test_all_systems_get_the_same_question_rules_and_llm_options(setup):
    _, bench, repo = setup
    item = bench.item("q001")
    rules = Rules()
    fake = SequenceLLM([ABSTAIN])
    llm = MeteredLLM(fake)
    outs = [answer_item(SYSTEMS[n], item, item.question, repo, rules, llm)
            for n in ("B1", "B2", "B3", "B4", "B4b")]
    options = [o["llm"]["calls"][0]["options"] for o in outs]
    assert all(o == options[0] for o in options) and options[0]["temperature"] == 0.0
    assert fake.systems[0] == fake.systems[1] == fake.systems[2] == fake.systems[4]
    assert "CALL GRAPH CONTEXT" in fake.systems[3]
    assert "CALL GRAPH CONTEXT" not in fake.systems[0]
    assert all(item.question in prompt for prompt in fake.prompts)
    assert all(len(o["evidence"]) <= rules.evidence_slots for o in outs)
    keys = [[e["key"] for e in o["evidence"]] for o in outs]
    assert keys[4] == keys[2]  # B4b sees exactly what B3 sees


def test_graph_expansion_adds_only_confirmed_neighbours_within_the_same_budget(setup):
    _, bench, repo = setup
    rules = Rules(evidence_slots=4, seed_slots=2)
    question = "Where is apply_tax defined and what does it do?"
    out, fake = run("B4", bench.item("q001"), repo, [ABSTAIN], rules, question=question)
    seeds = [e for e in out["evidence"] if e["source"] == "retrieval"]
    added = [e for e in out["evidence"] if e["source"] == "graph"]
    graph = repo.graph_context.graph
    symbols = repo.graph_context.symbols
    neighbours = set()
    for seed in seeds:
        for rel in graph.callers_of(seed["key"]) + graph.callees_of(seed["key"]):
            neighbours |= {rel.source, rel.target}
    neighbours = {key for key in neighbours if key in symbols} - {s["key"] for s in seeds}
    assert len(out["evidence"]) <= 4 and len(seeds) <= 2
    assert {a["key"] for a in added} <= neighbours and all("via" in a for a in added)
    assert bool(added) == bool(neighbours)
    order = [r["source"] for r in out["retrieved"]][: len(out["evidence"])]
    assert order == [e["source"] for e in out["evidence"]]
    assert ("via call graph" in fake.prompts[0]) == bool(added)


def test_validation_filters_claims_only_for_the_systems_that_use_it(setup):
    _, bench, repo = setup
    item = bench.item("q001")
    plain, _ = run("B3", item, repo, [UNSUPPORTED])
    assert plain["status"] == "answered" and plain["claims"][0]["kept"] is True
    assert plain["claims"][0]["verdict"] == "unsupported" and plain["removed_claims"] == []
    for name in ("B4", "B4b"):
        out, _ = run(name, item, repo, [UNSUPPORTED])
        assert out["status"] == "insufficient" and out["abstained"] is True
        assert out["abstained_by"] == "validation" and out["claims"][0]["kept"] is False
        assert len(out["removed_claims"]) == 1 and out["removed_claims"][0]["reasons"]


def test_a_partly_unsupported_answer_becomes_partial(setup):
    _, bench, repo = setup
    item = bench.item("q001")
    first, _ = run("B4", item, repo, [ABSTAIN])
    top = first["evidence"][0]
    text = (
        f"STATUS: ANSWERED\nFACTS:\n- `{top['qualname']}` is defined in `{top['file']}` [E1]\n"
        "- `refund_all_orders` is called by `send_email_report` [E1]\n"
        "INFERENCES:\n- none\nUNKNOWNS:\n- none"
    )
    out, _ = run("B4", item, repo, [text])
    assert out["status"] == "partial" and not out["abstained"]
    assert [c["kept"] for c in out["claims"]] == [True, False]
    assert [c["label"] for c in out["removed_claims"]] == ["F2"]


def test_a_model_abstention_is_recorded_as_such(setup):
    _, bench, repo = setup
    out, _ = run("B2", bench.item("q003"), repo, [ABSTAIN])
    assert out["abstained"] and out["abstained_by"] == "model" and out["claims"] == []


def test_a_debugging_answer_gets_a_logged_test_draft_with_one_retry(setup):
    _, bench, repo = setup
    item = bench.item("q005")
    out, fake = run("B3", item, repo, [DEBUG_ANSWER, TEST_OK])
    draft = out["test_draft"]
    assert draft["status"] == "drafted" and draft["attempts"] == 1
    assert draft["path"].startswith("tests/test_regression_") and "def test_x" in draft["code"]
    assert len(out["llm"]["calls"]) == 2
    retried, fake = run("B3", item, repo, [DEBUG_ANSWER, "NO_TEST: not needed", TEST_OK])
    assert retried["test_draft"]["attempts"] == 2 and retried["test_draft"]["status"] == "drafted"
    assert "YOUR PREVIOUS ANSWER WAS NOT USABLE" in fake.prompts[2]
    assert len(retried["llm"]["calls"]) == 3


def test_no_test_is_attempted_without_claims_or_for_other_categories(setup):
    _, bench, repo = setup
    skipped, _ = run("B3", bench.item("q005"), repo, [ABSTAIN])
    assert skipped["test_draft"]["status"] == "skipped"
    assert len(skipped["llm"]["calls"]) == 1
    other, _ = run("B3", bench.item("q001"), repo, [DEBUG_ANSWER, TEST_OK])
    assert other["test_draft"] is None and len(other["llm"]["calls"]) == 1


def test_an_llm_failure_becomes_an_error_record_not_an_exception(setup):
    _, bench, repo = setup
    error = LLMConnectionError("Cannot reach Ollama")
    out, _ = run("B3", bench.item("q005"), repo, [ABSTAIN], errors={1: error})
    assert out["status"] == "error" and "Cannot reach Ollama" in out["error"]
    assert out["claims"] == [] and out["test_draft"] is None and out["internal_error"] is False
    assert out["llm"]["calls"][0]["ok"] is False and out["timing"]["wall_seconds"] > 0


def test_every_record_carries_real_timings(setup):
    _, bench, repo = setup
    out, _ = run("B4", bench.item("q001"), repo, [ABSTAIN])
    timing = out["timing"]
    for key in ("wall_seconds", "cpu_seconds", "retrieval_seconds", "llm_seconds",
                "expansion_seconds", "validation_seconds"):
        assert timing[key] >= 0
    assert timing["wall_seconds"] >= timing["retrieval_seconds"]