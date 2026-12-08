import pytest
from api_helpers import open_api

TAX = "pricing/rates.py::apply_tax"
INVOICE_TOTAL = "pricing/invoice.py::invoice_total"
SHOW = "shop/display.py::ConsoleDisplay.show"


@pytest.fixture
def api(tmp_path):
    with open_api(tmp_path) as handle:
        yield handle


@pytest.fixture
def repo_id(api):
    return api.ingest(api.sample_repo()).json()["repo"]["id"]


def get(api, repo_id, path, **params):
    return api.client.get(f"/v1/repos/{repo_id}/graph/{path}", params=params)


def labels(rows):
    return {row["source_label"] if "source_label" in row else row["label"] for row in rows}


def test_the_graph_summary_describes_the_stored_graph(api, repo_id):
    body = get(api, repo_id, "summary").json()
    assert body["files_analyzed"] + body["files_skipped"] == 12
    assert body["nodes"] and body["edges"] and body["version"]["symbol_count"] == 15


def test_symbols_can_be_searched_by_name_or_file(api, repo_id):
    found = get(api, repo_id, "symbols", q="apply_tax").json()
    assert found["total"] >= 1 and found["symbols"][0]["key"] == TAX
    first = found["symbols"][0]
    assert (first["start_line"], first["end_line"]) == (6, 8)
    by_file = get(api, repo_id, "symbols", q="shop/").json()
    assert {s["file"].split("/")[0] for s in by_file["symbols"]} == {"shop"}
    everything = get(api, repo_id, "symbols", limit=3).json()
    assert everything["total"] == 15 and everything["truncated"]
    assert len(everything["symbols"]) == 3


def test_neighbors_show_callers_and_callees_with_their_certainty(api, repo_id):
    body = get(api, repo_id, "neighbors", symbol=TAX).json()
    assert {"invoice_total", "tax_only"} <= labels(body["callers"])
    assert all(r["certainty"] == "confirmed" for r in body["callers"])
    from_total = [r for r in body["callers"] if r["source_label"] == "invoice_total"]
    assert {r["line"] for r in from_total} == {8}
    callees = get(api, repo_id, "neighbors", symbol=INVOICE_TOTAL).json()["callees"]
    assert {"apply_discount", "apply_tax"} <= {r["target_label"] for r in callees}
    assert "NOT confirmed" in body["note"]


def test_an_uncertain_call_is_never_reported_as_confirmed(api, repo_id):
    body = get(api, repo_id, "neighbors", symbol=SHOW).json()
    candidates = body["callers"] + body["possible_callers"]
    rows = [r for r in candidates if r["source_label"] == "print_receipt"]
    assert rows and all(r["certainty"] == "uncertain" for r in rows)


def test_dependents_keep_known_and_inferred_apart(api, repo_id):
    body = get(api, repo_id, "dependents", symbol=TAX).json()
    by_label = {d["label"]: d["depth"] for d in body["known"]}
    assert by_label == {"invoice_total": 1, "tax_only": 1, "checkout": 2, "main": 3, "app.py": 4}
    assert body["inferred"] == [] and len(body["known_tests"]) == 4 and not body["truncated"]
    assert all(d["status"] == "known" and d["why"] for d in body["known"])
    shallow = get(api, repo_id, "dependents", symbol=TAX, max_depth=2).json()
    assert shallow["truncated"] and {d["label"] for d in shallow["known"]} == {
        "invoice_total", "tax_only", "checkout",
    }
    inferred = get(api, repo_id, "dependents", symbol=SHOW).json()
    assert inferred["known"] == []
    assert [d["label"] for d in inferred["inferred"]] == ["print_receipt"]
    assert "UNCERTAIN" in inferred["inferred"][0]["why"]


def test_unknown_symbols_and_bad_parameters_are_clear_errors(api, repo_id):
    missing = get(api, repo_id, "neighbors", symbol="nope.py::ghost")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "symbol_not_found"
    assert get(api, repo_id, "neighbors").status_code == 422
    assert get(api, repo_id, "dependents", symbol=TAX, max_depth=9).status_code == 422
    assert get(api, "0000000000", "summary").status_code == 404


def test_graph_endpoints_need_an_indexed_repository(api):
    entry, _ = api.state.registry.add(api.sample_repo())
    response = get(api, entry.id, "summary")
    assert response.status_code == 409 and response.json()["error"]["code"] == "not_indexed"
    assert api.state.embedder_loaded is False  # graph queries never load the embedding model