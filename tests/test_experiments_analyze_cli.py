import importlib.util
from pathlib import Path

import pytest
from experiments_run_helpers import make_world, plan_for
from memory_service_helpers import HashEmbedder

from core.experiments.runner import run_experiment
from services.llm_service import MockLLM

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "exp_analyze.py"


def load_cli():
    spec = importlib.util.spec_from_file_location("exp_analyze", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CLI = load_cli()


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cli")
    world = make_world(tmp)
    return run_experiment(plan_for(world), MockLLM(), HashEmbedder(), tmp / "results").run_dir


def test_the_metrics_command_prints_warnings_first_and_writes_files(run_dir, capsys, tmp_path):
    out = tmp_path / "out"
    args = ["metrics", "--run", str(run_dir), "--out", str(out), "--resamples", "200"]
    assert CLI.main(args) == 0
    text = capsys.readouterr().out
    assert text.index("WARNING: MOCK RUN") < text.index("B4:") and "B1:" in text
    assert (out / "analysis.json").exists() and (out / "per_item.csv").exists()


def test_the_grading_export_creates_blinded_sheets_and_keys(run_dir, capsys, tmp_path):
    out = tmp_path / "grading"
    assert CLI.main(["grading-export", "--run", str(run_dir), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Answer sheet:" in text and "WITHOUT opening" in text
    for name in ("answer_sheet.csv", "answer_key.csv", "audit_sheet.csv", "audit_key.csv"):
        assert (out / name).exists()


@pytest.mark.parametrize(
    "args",
    [["metrics", "--run", "no_such_run"], ["metrics", "--run", "x", "--grades", "g.csv"]],
)
def test_bad_input_gives_exit_code_1(args, capsys, run_dir):
    if args[2] == "x":
        args = [args[0], args[1], str(run_dir), *args[3:]]
    assert CLI.main(args) == 1
    assert "ERROR:" in capsys.readouterr().err