import importlib.util
from pathlib import Path

import pytest
from experiments_run_helpers import make_world, save
from memory_service_helpers import HashEmbedder

ROOT = Path(__file__).resolve().parents[1]


def load_cli():
    spec = importlib.util.spec_from_file_location("exp_run", ROOT / "scripts" / "exp_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CLI = load_cli()


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(CLI, "make_embedder", lambda: HashEmbedder())
    return make_world(tmp_path)


def args(world, *extra):
    return ["--benchmark", str(world.path), "--repo", f"imp={world.root}", *extra]


def test_a_dry_run_prints_the_plan_and_the_fixed_rules(world, capsys):
    assert CLI.main(args(world, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "Systems: B1, B2, B3, B4" in out and "Items selected: 5" in out
    assert "evidence_slots=8" in out and "No reasons to refuse." in out


def test_a_dry_run_reports_refusals(world, capsys):
    world.data["items"][0]["label"]["verified"] = False
    save(world)
    assert CLI.main(args(world, "--dry-run")) == 3
    assert "REFUSED: item q001" in capsys.readouterr().out


def test_a_mock_run_writes_a_log_and_prints_the_fingerprint(world, capsys, tmp_path):
    out_dir = tmp_path / "res"
    assert CLI.main(args(world, "--mock", "--out", str(out_dir), "--systems", "B3,B4")) == 0
    out = capsys.readouterr().out
    assert "Fingerprint:" in out and "Records written: 10" in out
    (run_dir,) = list(out_dir.iterdir())
    assert (run_dir / "run.jsonl").exists()


def test_the_determinism_check_runs_on_its_own(world, capsys):
    assert CLI.main(args(world, "--mock", "--check-determinism")) == 0
    assert "identical=True" in capsys.readouterr().out


def test_bad_rules_and_repo_arguments_give_exit_code_1(world, capsys):
    assert CLI.main(args(world, "--evidence-slots", "1")) == 1
    assert CLI.main(["--benchmark", str(world.path), "--repo", "imp"]) == 1
    assert "ERROR:" in capsys.readouterr().err