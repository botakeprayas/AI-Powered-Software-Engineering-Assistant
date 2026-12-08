import pytest
from api_helpers import TAX_EDIT, open_api
from impact_e2e_helpers import edit_diff
from memory_helpers import edit

RATES = "pricing/rates.py"
TAX_BODY = "    return round(amount * (1 + TAX_RATE), 3)"
README = (
    "diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n"
    "@@ -1 +1 @@\n-a\n+b\n"
)
OFF = {"use_git": False, "use_ruff": False}


@pytest.fixture
def api(tmp_path):
    with open_api(tmp_path) as handle:
        yield handle


@pytest.fixture
def repo(api):
    root = api.sample_repo()
    return root, api.ingest(root).json()["repo"]["id"]


def impact(api, repo_id, diff, **extra):
    return api.client.post(f"/v1/repos/{repo_id}/impact", json={"diff": diff, **OFF, **extra})


def test_the_affected_files_are_the_ones_known_by_hand(api, repo):
    _, repo_id = repo
    response = impact(api, repo_id, edit_diff(RATES, 8, TAX_BODY))
    body = response.json()
    assert response.status_code == 200 and body["heuristic"] is True
    assert "not probabilities" in body["disclaimer"] and body["freshness"] == "fresh"
    assert body["changed_files"] == [RATES]
    assert [r["file"] for r in body["affected_known"]] == [
        "app.py", "pricing/invoice.py", "shop/checkout.py",
    ]
    assert body["affected_inferred"] == []
    assert {t["test"] for t in body["tests"]} == {
        "tests/test_rates.py::test_apply_tax", "tests/test_invoice.py::test_invoice_total",
        "tests/test_invoice.py::test_tax_only", "tests/test_checkout.py::test_checkout",
    }
    assert body["test_command"].startswith("pytest ")


def test_every_factor_is_shown_and_missing_signals_are_left_out(api, repo):
    _, repo_id = repo
    (unit,) = impact(api, repo_id, edit_diff(RATES, 8, TAX_BODY)).json()["units"]
    assert unit["summary"]["changed code"] == "apply_tax" and unit["summary"]["rank"] == 1
    assert unit["summary"]["band"] in ("low", "medium", "high")
    factors = {f["factor"]: f for f in unit["factors"]}
    assert set(factors) == {"Dependents", "Graph position", "Test reach", "Code churn",
                            "Static analysis", "Change size"}
    assert factors["Dependents"]["points"] == "30/30"
    assert factors["Code churn"]["points"] == "not computed"
    assert all(f["what it means"] for f in unit["factors"])
    known = {d["code"] for d in unit["known"]}
    assert known == {"invoice_total", "tax_only", "checkout", "main", "app.py"}
    assert "lines 8 changed" in unit["what_changed"]


def test_an_inferred_impact_is_not_reported_as_known(api, repo):
    _, repo_id = repo
    diff = edit_diff("shop/display.py", 9, '        print(f"{value}")')
    body = impact(api, repo_id, diff).json()
    assert body["affected_known"] == []
    assert [r["file"] for r in body["affected_inferred"]] == ["shop/receipt.py"]
    assert "UNCERTAIN" in body["affected_inferred"][0]["why"]


def test_a_stale_index_is_refused_not_guessed(api, repo):
    root, repo_id = repo
    edit(root, RATES, *TAX_EDIT)
    response = impact(api, repo_id, edit_diff(RATES, 8, TAX_BODY))
    assert response.status_code == 409 and response.json()["error"]["code"] == "index_stale"


def test_a_diff_with_nothing_to_analyze_gives_an_honest_empty_report(api, repo):
    _, repo_id = repo
    body = impact(api, repo_id, README).json()
    assert body["units"] == [] and body["affected_known"] == []
    assert body["skipped"][0]["file"] == "README.md"
    assert any("No changed Python code could be mapped" in n for n in body["notes"])


@pytest.mark.parametrize(
    "body",
    [{"diff": ""}, {"diff": "x", "base": "sideways"}, {"diff": "x", "max_depth": 9},
     {"diff": "x", "extra": True}],
)
def test_bad_requests_are_422_and_unknown_repositories_404(api, repo, body):
    _, repo_id = repo
    assert api.client.post(f"/v1/repos/{repo_id}/impact", json=body).status_code == 422
    assert impact(api, "0000000000", README).status_code == 404


def test_impact_needs_an_indexed_repository(api):
    entry, _ = api.state.registry.add(api.sample_repo())
    response = impact(api, entry.id, README)
    assert response.status_code == 409 and response.json()["error"]["code"] == "not_indexed"