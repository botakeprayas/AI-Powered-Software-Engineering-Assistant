import httpx
import pytest
from api_helpers import KEY, open_api
from impact_e2e_helpers import edit_diff
from memory_service_helpers import QUESTION

from frontend.client import ApiClient, ApiClientError

RATES = "pricing/rates.py"


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("QA_MIN_COSINE", "-1")
    monkeypatch.setenv("EVAL_LOG_PATH", str(tmp_path / "log.jsonl"))


def mock_client(handler, key=""):
    transport = httpx.MockTransport(handler)
    http = httpx.Client(base_url="http://api.test", transport=transport)
    return ApiClient("http://api.test", key, http=http)


def test_every_endpoint_works_through_the_client(tmp_path):
    with open_api(tmp_path, allow_mock=True) as api:
        client = ApiClient(http=api.client)
        assert client.health() == {"status": "ok"} and client.ready()["status"] == "ready"
        assert client.info()["llm_provider"] == "mock"
        result = client.ingest(str(api.sample_repo()))
        repo_id = result["repo"]["id"]
        assert result["symbols_total"] == 15 and client.list_repos()[0]["id"] == repo_id
        assert client.freshness(repo_id)["status"] == "fresh"
        hits = client.search(repo_id, "sales tax", top_k=3, include_code=True)["hits"]
        assert 1 <= len(hits) <= 3 and hits[0]["code"]
        answer = client.chat(repo_id, QUESTION, judge=False, mock=True)
        history = client.answers(repo_id)
        assert answer["version"]["label"] and history[0]["id"] == answer["history_id"]
        assert client.answer(repo_id, answer["history_id"])["outdated"] is False
        assert client.graph_summary(repo_id)["version"]["symbol_count"] == 15
        key = "pricing/rates.py::apply_tax"
        assert client.symbols(repo_id, "apply_tax")["symbols"][0]["key"] == key
        callers = client.neighbors(repo_id, key)["callers"]
        assert {r["source_label"] for r in callers} >= {"invoice_total"}
        assert len(client.dependents(repo_id, key, 4)["known"]) == 5
        diff = edit_diff(RATES, 8, "    return round(amount * (1 + TAX_RATE), 3)")
        report = client.impact(repo_id, diff, use_git=False, use_ruff=False)
        assert report["heuristic"] is True and report["changed_files"] == [RATES]
        assert client.benchmarks() == [] and client.runs() == []
        client.delete_repo(repo_id)
        assert client.list_repos() == []


def test_api_errors_become_client_errors_with_code_status_and_request_id(tmp_path):
    with open_api(tmp_path) as api:
        client = ApiClient(http=api.client)
        with pytest.raises(ApiClientError) as missing:
            client.freshness("0000000000")
        error = missing.value
        assert (error.status, error.code) == (404, "repo_not_found") and error.request_id
        with pytest.raises(ApiClientError) as outside:
            client.ingest(str(tmp_path.parent))
        assert outside.value.status == 403 and outside.value.code == "path_not_allowed"
        with pytest.raises(ApiClientError) as invalid:
            client.search("0000000000", "x", top_k=99)
        assert invalid.value.status == 422 and isinstance(invalid.value.details, list)


def test_the_key_is_sent_and_never_shown(tmp_path):
    with open_api(tmp_path, api_key=KEY) as api:
        with pytest.raises(ApiClientError) as denied:
            ApiClient(http=api.client).list_repos()
        assert denied.value.status == 401 and denied.value.code == "unauthorized"
        keyed = ApiClient(api_key=KEY, http=api.client)
        assert keyed.list_repos() == [] and KEY not in repr(keyed)
        assert KEY not in str(denied.value)


def test_a_server_that_is_not_our_api_is_still_reported_clearly():
    client = mock_client(lambda request: httpx.Response(502, text="<html>bad gateway</html>"))
    with pytest.raises(ApiClientError) as bad:
        client.list_repos()
    assert (bad.value.status, bad.value.code) == (502, "http_error")
    assert "bad gateway" not in bad.value.message


def test_a_down_or_slow_api_gives_codes_the_page_can_explain():
    def refuse(request):
        raise httpx.ConnectError("refused")

    def slow(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(ApiClientError) as down:
        mock_client(refuse).health()
    assert (down.value.status, down.value.code) == (0, "api_unreachable")
    assert "Is it running?" in down.value.message
    with pytest.raises(ApiClientError) as late:
        mock_client(slow).health()
    assert late.value.code == "timeout"


def test_the_ready_answer_is_returned_even_when_the_api_says_503():
    body = {"status": "not_ready", "checks": {"registry": "error"}}
    client = mock_client(lambda request: httpx.Response(503, json=body))
    assert client.ready() == body
    other = mock_client(lambda request: httpx.Response(500, json={"x": 1}))
    with pytest.raises(ApiClientError):
        other.ready()


def test_the_key_header_is_attached_only_when_a_key_is_configured():
    seen = []

    def handler(request):
        seen.append(request.headers.get("x-api-key"))
        return httpx.Response(200, json=[])

    mock_client(handler, key="s" * 20).list_repos()
    mock_client(handler).list_repos()
    assert seen == ["s" * 20, None]