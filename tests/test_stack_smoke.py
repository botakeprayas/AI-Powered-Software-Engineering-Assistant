import importlib.util
import sys
from pathlib import Path

import pytest
from api_helpers import KEY, open_api

from frontend.client import ApiClient

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "stack_smoke.py"
STEP_NAMES = [
    "health", "ready", "info", "index a repository", "index is fresh", "search", "graph", "chat",
]


def load_cli():
    spec = importlib.util.spec_from_file_location("stack_smoke", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["stack_smoke"] = module  # dataclasses needs the module to be registered
    spec.loader.exec_module(module)
    return module


SMOKE = load_cli()


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("QA_MIN_COSINE", "-1")
    monkeypatch.setenv("EVAL_LOG_PATH", str(tmp_path / "log.jsonl"))


def test_a_healthy_stack_passes_every_step(tmp_path):
    with open_api(tmp_path, api_key=KEY, allow_mock=True) as api:
        client = ApiClient(api_key=KEY, http=api.client)
        lines = []
        steps = SMOKE.run_smoke(
            client, str(api.sample_repo()), chat=True, mock=True, log=lines.append
        )
    assert [s.name for s in steps] == STEP_NAMES
    assert all(s.ok for s in steps), lines
    assert any("15 symbols" in s.detail for s in steps)


def test_a_failing_step_is_reported_and_later_steps_do_not_run(tmp_path):
    with open_api(tmp_path) as api:
        client = ApiClient(http=api.client)
        steps = SMOKE.run_smoke(client, str(tmp_path.parent), log=lambda line: None)
    names = [s.name for s in steps]
    assert names[-1] == "index a repository" and not steps[-1].ok
    assert "path_not_allowed" in steps[-1].detail and "search" not in names


def test_a_wrong_key_is_a_failed_step_with_a_clear_code(tmp_path):
    with open_api(tmp_path, api_key=KEY) as api:
        client = ApiClient(api_key="wrong-key-wrong-key", http=api.client)
        steps = SMOKE.run_smoke(client, str(api.sample_repo()), log=lambda line: None)
    failed = [s for s in steps if not s.ok]
    assert failed and failed[0].name == "info" and "unauthorized" in failed[0].detail


def test_the_command_line_reports_an_unreachable_api_and_a_missing_key_file(tmp_path, capsys):
    assert SMOKE.main(["--url", "http://127.0.0.1:9", "--path", "/repos/x"]) == 2
    assert "api_unreachable" in capsys.readouterr().out
    missing = str(tmp_path / "none.txt")
    assert SMOKE.main(["--path", "/repos/x", "--key-file", missing]) == 1
    assert "key file could not be read" in capsys.readouterr().err