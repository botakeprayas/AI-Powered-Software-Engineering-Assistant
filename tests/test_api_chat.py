import pytest
from api_helpers import TAX_EDIT, open_api
from memory_helpers import edit
from memory_service_helpers import QUESTION

from services.llm_service import LLMConnectionError, MockLLM


@pytest.fixture(autouse=True)
def chat_env(monkeypatch, tmp_path):
    monkeypatch.setenv("QA_MIN_COSINE", "-1")  # let the fake embedder's evidence through
    monkeypatch.setenv("EVAL_LOG_PATH", str(tmp_path / "log.jsonl"))


def chat(api, repo_id, **extra):
    body = {"question": QUESTION, "judge": False, **extra}
    return api.client.post(f"/v1/repos/{repo_id}/chat", json=body)


def indexed(api):
    root = api.sample_repo()
    body = api.ingest(root).json()
    return root, body["repo"]["id"], body["version"]["label"]


def test_an_answer_is_tagged_with_its_version_and_stored(tmp_path):
    with open_api(tmp_path, llm=MockLLM()) as api:
        _, repo_id, label = indexed(api)
        response = chat(api, repo_id)
        body = response.json()
        assert response.status_code == 200 and body["status"] == "answered"
        assert body["version"]["label"] == label and body["version"]["commit"] is None
        assert body["freshness"] == "fresh" and body["from_history"] is False
        assert body["citations"] and all(c["version"] == label for c in body["citations"])
        assert body["history_id"] == 1 and body["mock"] is True
        assert "Facts from the code" in body["markdown"]
        assert body["evidence_level"] is None or isinstance(body["evidence_level"], str)
        listed = api.client.get(f"/v1/repos/{repo_id}/answers").json()
        shown = [(a["id"], a["version_label"], a["outdated"]) for a in listed]
        assert shown == [(1, label, False)]


def test_the_three_stale_policies_and_how_old_answers_are_marked(tmp_path):
    llm = MockLLM()
    with open_api(tmp_path, llm=llm) as api:
        root, repo_id, first = indexed(api)
        assert chat(api, repo_id).status_code == 200
        edit(root, "pricing/rates.py", *TAX_EDIT)
        blocked = chat(api, repo_id, policy="block")
        assert blocked.status_code == 409 and blocked.json()["error"]["code"] == "answer_blocked"
        assert blocked.json()["error"]["details"]["freshness"] == "stale" and llm.calls == 1
        warned = chat(api, repo_id, policy="warn").json()
        assert warned["freshness"] == "stale" and warned["version"]["label"] == first
        assert warned["warnings"][0].startswith("STALE INDEX")
        updated = chat(api, repo_id, policy="update").json()
        assert "1 modified" in updated["index_update"] and updated["freshness_before"] == "stale"
        assert updated["version"]["label"] != first and updated["freshness"] == "fresh"
        records = api.client.get(f"/v1/repos/{repo_id}/answers").json()
        assert [(r["id"], r["outdated"]) for r in records] == [(3, False), (2, True), (1, True)]
        detail = api.client.get(f"/v1/repos/{repo_id}/answers/1").json()
        assert detail["outdated"] and first in detail["outdated_reason"]
        assert detail["markdown"].startswith("> **OUTDATED:**") and detail["citations"]
        assert api.client.get(f"/v1/repos/{repo_id}/answers/99").status_code == 404


def test_a_stored_answer_is_reused_only_for_identical_content(tmp_path):
    llm = MockLLM()
    with open_api(tmp_path, llm=llm) as api:
        root, repo_id, _ = indexed(api)
        first = chat(api, repo_id).json()
        again = chat(api, repo_id, reuse=True).json()
        assert again["from_history"] is True and again["history_id"] == first["history_id"]
        assert llm.calls == 1
        edit(root, "pricing/rates.py", *TAX_EDIT)
        changed = chat(api, repo_id, reuse=True).json()
        assert changed["from_history"] is False and llm.calls == 2


def test_the_mock_provider_is_refused_unless_the_server_allows_it(tmp_path):
    with open_api(tmp_path) as api:
        _, repo_id, _ = indexed(api)
        refused = chat(api, repo_id, mock=True)
        error = refused.json()["error"]
        assert refused.status_code == 403 and error["code"] == "mock_not_allowed"
    with open_api(tmp_path / "ok", allow_mock=True) as api:
        _, repo_id, _ = indexed(api)
        assert chat(api, repo_id, mock=True).status_code == 200


def test_a_failing_model_gives_503_with_its_message(tmp_path):
    llm = MockLLM(error=LLMConnectionError("Cannot reach Ollama at localhost"))
    with open_api(tmp_path, llm=llm) as api:
        _, repo_id, _ = indexed(api)
        response = chat(api, repo_id)
        assert response.status_code == 503 and response.json()["error"]["code"] == "llm_error"
        assert "Cannot reach Ollama" in response.json()["error"]["message"]
        assert api.client.get(f"/v1/repos/{repo_id}/answers").json() == []  # errors are not stored


def test_chat_needs_an_indexed_known_repository_and_valid_input(tmp_path):
    with open_api(tmp_path) as api:
        entry, _ = api.state.registry.add(api.sample_repo("unindexed"))
        unindexed = chat(api, entry.id)
        assert unindexed.status_code == 409
        assert unindexed.json()["error"]["code"] == "not_indexed"
        assert chat(api, "0000000000").status_code == 404
        _, repo_id, _ = indexed(api)
        bad_bodies = (
            {"question": "hi"}, {"question": QUESTION, "policy": "sometimes"},
            {"question": QUESTION, "extra": 1}, {"question": "x" * 4001},
        )
        for body in bad_bodies:
            response = api.client.post(f"/v1/repos/{repo_id}/chat", json=body)
            assert response.status_code == 422