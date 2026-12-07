import pytest
from api_helpers import TAX_EDIT, open_api
from memory_helpers import edit

QUERY = "how is sales tax added to an amount"


@pytest.fixture
def api(tmp_path):
    with open_api(tmp_path) as handle:
        yield handle


@pytest.fixture
def indexed(api):
    root = api.sample_repo()
    body = api.ingest(root).json()
    return root, body["repo"]["id"], body["version"]


def search(api, repo_id, **body):
    return api.client.post(f"/v1/repos/{repo_id}/search", json={"query": QUERY, **body})


def test_every_mode_returns_ranked_hits_with_their_location(api, indexed):
    _, repo_id, version = indexed
    for mode in ("keyword", "semantic", "hybrid"):
        response = search(api, repo_id, mode=mode, top_k=4)
        body = response.json()
        assert response.status_code == 200 and body["mode"] == mode
        assert body["version"]["label"] == version["label"] and body["freshness"] == "fresh"
        assert 1 <= len(body["hits"]) <= 4 and body["warnings"] == []
        assert [h["rank"] for h in body["hits"]] == list(range(1, len(body["hits"]) + 1))
        hit = body["hits"][0]
        assert hit["file"].endswith(".py") and hit["start_line"] <= hit["end_line"]
        assert hit["code"] is None
    keyword = search(api, repo_id, mode="keyword").json()["hits"][0]
    assert keyword["semantic_score"] is None and keyword["keyword_rank"] is not None
    semantic = search(api, repo_id, mode="semantic").json()["hits"][0]
    assert semantic["semantic_score"] is not None and semantic["keyword_rank"] is None


def test_code_is_included_only_on_request_and_is_capped(api, indexed):
    _, repo_id, _ = indexed
    hits = search(api, repo_id, include_code=True).json()["hits"]
    assert all(h["code"] and len(h["code"]) <= 1200 for h in hits)


def test_a_stale_index_is_reported_and_results_name_the_indexed_version(api, indexed):
    root, repo_id, version = indexed
    edit(root, "pricing/rates.py", *TAX_EDIT)
    body = search(api, repo_id).json()
    assert body["freshness"] == "stale" and body["version"]["label"] == version["label"]
    assert body["warnings"][0].startswith("STALE INDEX")
    assert "pricing/rates.py" in body["warnings"][0]
    quick = search(api, repo_id, check_freshness=False).json()
    assert quick["freshness"] is None and quick["warnings"] == []


def test_searching_an_unindexed_repository_says_to_index_it_first(api):
    entry, _ = api.state.registry.add(api.sample_repo())
    response = search(api, entry.id)
    assert response.status_code == 409 and response.json()["error"]["code"] == "not_indexed"
    assert search(api, "0000000000").status_code == 404


@pytest.mark.parametrize(
    "body",
    [{"query": ""}, {"query": "x" * 2001}, {"query": "ok", "top_k": 0},
     {"query": "ok", "top_k": 51}, {"query": "ok", "mode": "fuzzy"}, {"query": "ok", "extra": 1}],
)
def test_bad_search_requests_are_422(api, indexed, body):
    _, repo_id, _ = indexed
    response = api.client.post(f"/v1/repos/{repo_id}/search", json=body)
    assert response.status_code == 422 and response.json()["error"]["details"]


def test_the_embedding_model_is_loaded_lazily_and_only_once(api):
    assert api.state.embedder_loaded is False
    root = api.sample_repo()
    repo_id = api.ingest(root).json()["repo"]["id"]
    assert api.state.embedder_loaded is True
    first = api.state.embedder()
    search(api, repo_id)
    assert api.state.embedder() is first