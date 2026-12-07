import pytest
from api_helpers import TAX_EDIT, open_api
from memory_helpers import edit

from api.registry import repo_id_for
from core.memory.service import MemoryService


@pytest.fixture
def api(tmp_path):
    with open_api(tmp_path) as handle:
        yield handle


def test_ingesting_creates_a_version_and_a_second_call_changes_nothing(api):
    root = api.sample_repo()
    first = api.ingest(root)
    body = first.json()
    assert first.status_code == 201 and body["repo"]["id"] == repo_id_for(root)
    assert body["created_version"] and body["first_index"] and body["vectors_ready"]
    assert body["symbols_total"] == 15 and body["changes"]["counts"]["added"] == 12
    assert body["embedded"] == 15 and body["graph_mode"] == "full"
    assert body["version"]["label"].startswith("files:") and body["version"]["commit"] is None
    again = api.ingest(root)
    assert again.status_code == 200 and again.json()["created_version"] is False
    assert again.json()["embedded"] == 0 and again.json()["reused"] == 15
    assert api.embedder.texts_embedded == 15  # nothing was embedded twice


def test_a_changed_file_is_the_only_thing_reprocessed(api):
    root = api.sample_repo()
    api.ingest(root)
    edit(root, "pricing/rates.py", *TAX_EDIT)
    body = api.ingest(root).json()
    assert body["changes"]["counts"]["modified"] == 1
    assert body["changes"]["modified"] == ["pricing/rates.py"]
    assert (body["files_extracted"], body["embedded"], body["reused"]) == (1, 1, 14)
    assert body["graph_mode"] == "partial" and body["created_version"] is True


def test_paths_outside_the_allowed_folders_are_refused(api):
    outside_paths = (
        api.tmp.parent, api.tmp / "..", api.tmp.with_name(api.tmp.name + "-evil"),
    )
    for outside in outside_paths:
        response = api.ingest(outside)
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "path_not_allowed"
        assert "allowed_roots" in response.json()["error"]["details"]


def test_a_missing_folder_is_a_clear_400_and_registers_nothing(api):
    response = api.ingest(api.tmp / "nope")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_repository"
    assert api.client.get("/v1/repos").json() == []


def test_repositories_can_be_listed_shown_and_deregistered(api):
    root = api.sample_repo()
    repo_id = api.ingest(root).json()["repo"]["id"]
    listed = api.client.get("/v1/repos").json()
    assert [r["id"] for r in listed] == [repo_id] and listed[0]["version_label"]
    assert api.client.get(f"/v1/repos/{repo_id}").json()["name"] == "repo"
    assert api.client.delete(f"/v1/repos/{repo_id}").status_code == 204
    gone = api.client.get(f"/v1/repos/{repo_id}")
    assert gone.status_code == 404 and gone.json()["error"]["code"] == "repo_not_found"
    assert (api.tmp / "repo").is_dir()  # deregistering never deletes the project


def test_freshness_turns_stale_after_an_edit_and_names_the_file(api):
    root = api.sample_repo()
    repo_id = api.ingest(root).json()["repo"]["id"]
    fresh = api.client.get(f"/v1/repos/{repo_id}/freshness").json()
    assert fresh["status"] == "fresh" and fresh["changes"]["counts"]["modified"] == 0
    edit(root, "pricing/rates.py", *TAX_EDIT)
    stale = api.client.get(f"/v1/repos/{repo_id}/freshness").json()
    assert stale["status"] == "stale" and stale["indexed_version"]["id"] == 1
    assert stale["changes"]["modified"] == ["pricing/rates.py"]
    assert "pricing/rates.py" in " ".join(stale["reasons"])


def test_an_unknown_repository_is_a_404(api):
    response = api.client.get("/v1/repos/0000000000/freshness")
    assert response.status_code == 404 and response.json()["error"]["code"] == "repo_not_found"


def test_a_busy_repository_refuses_a_second_ingest_with_409(api):
    root = api.sample_repo()
    entry, _ = api.state.registry.add(root)
    with api.state.repo(entry):
        response = api.ingest(root)
    assert response.status_code == 409 and response.json()["error"]["code"] == "repo_busy"
    # The folder was registered above, so this is an update of a known repository (200).
    released = api.ingest(root)
    assert released.status_code == 200 and released.json()["created_version"] is True


def test_an_unexpected_error_hides_the_details_but_keeps_the_request_id(api, monkeypatch):
    root = api.sample_repo()
    repo_id = api.ingest(root).json()["repo"]["id"]

    def boom(self):
        raise RuntimeError("secret detail from inside")

    monkeypatch.setattr(MemoryService, "freshness", boom)
    response = api.client.get(f"/v1/repos/{repo_id}/freshness")
    error = response.json()["error"]
    assert response.status_code == 500 and error["code"] == "internal_error"
    assert "secret detail" not in response.text and "Traceback" not in response.text
    assert error["request_id"] == response.headers["x-request-id"]