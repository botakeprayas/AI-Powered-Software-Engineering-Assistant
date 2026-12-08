import json

import pytest
from api_helpers import open_api
from experiments_helpers import digest_of, good_data, make_repo, write_helper_files
from experiments_run_helpers import make_world, plan_for
from memory_service_helpers import HashEmbedder

from core.experiments.analysis import analyze, write_outputs
from core.experiments.runner import run_experiment
from services.llm_service import MockLLM


@pytest.fixture
def api(tmp_path):
    with open_api(tmp_path) as handle:
        yield handle


def make_benchmark(api):
    root = make_repo(api.tmp / "toy")
    folder = api.state.settings.benchmark_dir
    folder.mkdir(exist_ok=True)
    write_helper_files(folder)
    (folder / "bench.json").write_text(json.dumps(good_data(digest_of(root))), encoding="utf-8")
    return root


def build_run(api, analyzed=True):
    world = make_world(api.tmp)
    results = api.state.settings.results_dir
    run_dir = run_experiment(plan_for(world), MockLLM(), HashEmbedder(), results).run_dir
    if analyzed:
        write_outputs(analyze(run_dir, resamples=100), run_dir)
    return run_dir


def validate(api, **extra):
    body = {"benchmark": "bench.json", **extra}
    return api.client.post("/v1/eval/benchmarks/validate", json=body)


def test_benchmarks_are_listed_and_validated_against_the_real_repository(api):
    assert api.client.get("/v1/eval/benchmarks").json() == []
    root = make_benchmark(api)
    assert api.client.get("/v1/eval/benchmarks").json() == ["bench.json"]
    body = validate(api, repos={"toy": str(root)}, strict=True).json()
    assert body["ok"] and body["errors"] == 0 and body["repository_check_done"] is True
    assert body["summary"]["items"] == 6 and set(body["digests"]) == {"dev", "test"}
    (root / "extra.py").write_text("x = 1\n", encoding="utf-8")  # the repository changed
    changed = validate(api, repos={"toy": str(root)}).json()
    assert changed["ok"] is False
    assert any("tree digest differs" in p["message"] for p in changed["problems"])


def test_validation_without_a_repository_says_the_check_was_not_done(api):
    make_benchmark(api)
    body = validate(api).json()
    assert body["ok"] and body["repository_check_done"] is False


def test_benchmark_names_and_repository_paths_are_restricted(api):
    root = make_benchmark(api)
    for name in ("../bench.json", "bench.txt", "a/b.json", ".hidden.json"):
        response = api.client.post("/v1/eval/benchmarks/validate", json={"benchmark": name})
        assert response.status_code == 422
    missing = api.client.post("/v1/eval/benchmarks/validate", json={"benchmark": "none.json"})
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "benchmark_not_found"
    outside = validate(api, repos={"toy": str(api.tmp.parent)})
    assert outside.status_code == 403 and root.is_dir()


def test_runs_are_listed_with_their_state(api):
    assert api.client.get("/v1/eval/runs").json() == []
    run_dir = build_run(api)
    (item,) = api.client.get("/v1/eval/runs").json()
    assert item["run_id"] == run_dir.name and item["mock"] is True and item["finished"] is True
    assert item["systems"] == ["B1", "B2", "B3", "B4"] and item["items"] == 5
    assert item["analyzed"] is True and item["has_report"] is False


def test_an_analyzed_run_is_readable_and_mock_runs_are_flagged(api):
    run_id = build_run(api).name
    body = api.client.get(f"/v1/eval/runs/{run_id}").json()
    analysis = body["analysis"]
    assert analysis["run"]["mock"] is True and analysis["warnings"][0].startswith("MOCK RUN")
    assert "B4" in analysis["summary"] and "per_item" not in analysis
    full = api.client.get(f"/v1/eval/runs/{run_id}", params={"include_per_item": True}).json()
    assert len(full["analysis"]["per_item"]) == 20


def test_an_unanalyzed_run_and_a_missing_report_say_what_to_do(api):
    run_dir = build_run(api, analyzed=False)
    response = api.client.get(f"/v1/eval/runs/{run_dir.name}")
    assert response.status_code == 409 and response.json()["error"]["code"] == "not_analyzed"
    missing = api.client.get(f"/v1/eval/runs/{run_dir.name}/report")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "report_not_found"
    (run_dir / "report").mkdir()
    (run_dir / "report" / "report.md").write_text("# fixture report\n", encoding="utf-8")
    shown = api.client.get(f"/v1/eval/runs/{run_dir.name}/report")
    assert shown.status_code == 200 and shown.text == "# fixture report\n"
    assert shown.headers["content-type"].startswith("text/markdown")


def test_run_ids_cannot_escape_the_results_folder(api):
    build_run(api)
    # A bare ".." never reaches the server: the HTTP client turns it into "/v1/eval/".
    # What the server checks is the id pattern, which must start with a letter or digit.
    for bad_id in (".hidden", "..bad", "-start", "x" * 90):
        assert api.client.get(f"/v1/eval/runs/{bad_id}").status_code == 422
    unknown = api.client.get("/v1/eval/runs/nothing-here")
    assert unknown.status_code == 404 and unknown.json()["error"]["code"] == "run_not_found"