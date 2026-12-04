import importlib.util
import json
import re
from pathlib import Path

import pytest
from experiments_helpers import digest_of, good_data, make_repo, write_helper_files

from core.experiments.benchmark import parse_benchmark

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VALIDATE = load("bench_validate")
HELPER = load("bench_label_helper")


@pytest.fixture
def world(tmp_path):
    root = make_repo(tmp_path / "toy")
    base = tmp_path / "bench"
    base.mkdir()
    write_helper_files(base)
    data = good_data(digest_of(root))
    path = base / "bench.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return root, path, data


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_a_valid_benchmark_passes_with_a_repository_check(world, capsys):
    root, path, _ = world
    assert VALIDATE.main([str(path), "--repo", f"toy={root}"]) == 0
    out = capsys.readouterr().out
    assert "0 error(s)" in out and "Items: 6" in out and "Repository check: done" in out


def test_without_a_repository_the_check_says_it_was_not_done(world, capsys):
    _, path, _ = world
    assert VALIDATE.main([str(path)]) == 0
    assert "NOT done" in capsys.readouterr().out


def test_errors_give_exit_code_3_and_are_listed(world, capsys):
    root, path, data = world
    data["items"][0]["gold"]["evidence"][0]["end_line"] = 99
    save(path, data)
    assert VALIDATE.main([str(path), "--repo", f"toy={root}"]) == 3
    out = capsys.readouterr().out
    assert "ERROR" in out and "beyond the end" in out


def test_strict_mode_refuses_unverified_gold(world, capsys):
    root, path, data = world
    data["items"][0]["label"]["verified"] = False
    save(path, data)
    assert VALIDATE.main([str(path), "--repo", f"toy={root}"]) == 0
    assert VALIDATE.main([str(path), "--repo", f"toy={root}", "--strict"]) == 3
    assert "not verified" in capsys.readouterr().out


def test_the_digest_of_a_split_can_be_printed(world, capsys):
    root, path, data = world
    assert VALIDATE.main([str(path), "--digest", "test"]) == 0
    out = capsys.readouterr().out
    expected = parse_benchmark(data).benchmark.digests["test"]
    assert f"Digest of the test split: {expected}" in out
    assert re.search(r"[0-9a-f]{64}", out)


@pytest.mark.parametrize("args", [["missing.json"], ["x.json", "--repo", "toy"]])
def test_bad_input_gives_exit_code_1(args, capsys, tmp_path):
    if args[0] == "x.json":
        (tmp_path / "x.json").write_text("{}", encoding="utf-8")
        args = [str(tmp_path / "x.json"), *args[1:]]
    assert VALIDATE.main(args) == 1
    assert "ERROR:" in capsys.readouterr().err


def test_the_label_helper_prints_candidates_with_a_clear_warning(world, capsys):
    root, _, _ = world
    assert HELPER.main(["find", "--repo", str(root), "return tax("]) == 0
    out = capsys.readouterr().out
    assert "NOT GOLD" in out and "pkg/invoice.py:7  [total]" in out
    assert HELPER.main(["find", "--repo", str(root), "no such text anywhere"]) == 0
    assert "No matches." in capsys.readouterr().out
    assert HELPER.main(["symbols", "--repo", str(root), "--file", "pkg/rates.py"]) == 0
    assert "tax  function  4-6" in capsys.readouterr().out
    args = ["show", "--repo", str(root), "--file", "pkg/invoice.py", "--start", "5", "--end", "7"]
    assert HELPER.main(args) == 0
    out = capsys.readouterr().out
    assert "def total(amount):" in out and '"anchor": "def total(amount):"' in out


def test_the_label_helper_reports_bad_requests(world, capsys):
    root, _, _ = world
    args = ["show", "--repo", str(root), "--file", "nope.py", "--start", "1", "--end", "2"]
    assert HELPER.main(args) == 1
    assert "not an indexed Python file" in capsys.readouterr().err