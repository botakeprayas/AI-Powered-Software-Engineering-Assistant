import importlib.util
import json
from pathlib import Path

import pytest
from experiments_run_helpers import make_world, plan_for
from memory_service_helpers import HashEmbedder

from core.experiments.analysis import analyze, write_outputs
from core.experiments.report import write_report
from core.experiments.runner import run_experiment
from services.llm_service import MockLLM

ROOT = Path(__file__).resolve().parents[1]


def load_cli():
    spec = importlib.util.spec_from_file_location("exp_report", ROOT / "scripts" / "exp_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CLI = load_cli()


@pytest.fixture(scope="module")
def analyzed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("report")
    world = make_world(tmp)
    run_dir = run_experiment(plan_for(world), MockLLM(), HashEmbedder(), tmp / "results").run_dir
    write_outputs(analyze(run_dir, resamples=200), run_dir)
    return run_dir


def test_a_mock_run_produces_a_report_stamped_as_development(analyzed):
    result = write_report(analyzed)
    text = result["report"].read_text(encoding="utf-8")
    assert result["development"] is True
    assert text.index("DEVELOPMENT REPORT") < text.index("## 1. Question and design")
    assert "the run used the MOCK provider" in text
    for heading in ("## 3. Primary comparisons", "## 7. Regressions", "## 9. Latency",
                    "## 12. Limitations", "## 13. Related work and novelty"):
        assert heading in text
    assert "Novelty claim: **NOT MADE**" in text and "TODO(author)" in text
    assert "None of these was read in full" in text
    assert "not corrected for multiple testing" in text


def test_the_report_lists_every_system_the_rules_and_the_reproducibility_facts(analyzed):
    text = write_report(analyzed)["report"].read_text(encoding="utf-8")
    for needle in ("keyword (BM25) retrieval + LLM", "hybrid + graph expansion + validation",
                   "evidence_slots", "fingerprint", "benchmark file sha256", "Nondeterminism"):
        assert needle in text


def test_error_analysis_and_tables_are_written(analyzed):
    result = write_report(analyzed, out_dir=analyzed / "report2")
    assert result["cases"].exists() and (analyzed / "report2" / "tables").is_dir()
    header = result["cases"].read_text(encoding="utf-8-sig").splitlines()[0]
    assert header.startswith("outcome,item,category")


def test_an_author_supplied_novelty_text_replaces_the_placeholder(analyzed):
    text = write_report(analyzed, novelty_text="My documented claim.")["report"].read_text(
        encoding="utf-8")
    assert "My documented claim." in text and "NOT MADE" not in text


def test_an_analysis_from_another_run_is_refused(analyzed, tmp_path):
    data = json.loads((analyzed / "analysis.json").read_text(encoding="utf-8"))
    data["run"]["fingerprint"] = "0" * 64
    wrong = tmp_path / "analysis.json"
    wrong.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprints differ"):
        write_report(analyzed, analysis_path=wrong)
    with pytest.raises(FileNotFoundError):
        write_report(analyzed, analysis_path=tmp_path / "nope.json")


def test_the_command_line_builds_the_report_and_reports_problems(analyzed, capsys, tmp_path):
    out = tmp_path / "rep"
    assert CLI.main(["--run", str(analyzed), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "DEVELOPMENT REPORT" in text and (out / "report.md").exists()
    assert CLI.main(["--run", str(tmp_path / "nowhere")]) == 1
    assert "ERROR:" in capsys.readouterr().err