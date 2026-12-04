import pytest
from experiments_helpers import make_repo
from memory_helpers import write

from core.experiments.labeling import (
    LabelingError,
    find_text,
    indexed_python_files,
    show_range,
    symbols_in_file,
)


@pytest.fixture
def repo(tmp_path):
    root = make_repo(tmp_path / "toy")
    write(root, ".env", "return tax(\n")
    write(root, ".venv/pyvenv.cfg", "home = x\n")
    write(root, ".venv/lib/x.py", "def f():\n    return tax(1)\n")
    write(root, "secrets.py", "return tax(\n")
    return root


def test_only_the_files_the_scanner_keeps_are_searched(repo):
    assert indexed_python_files(repo) == [
        "pkg/__init__.py", "pkg/invoice.py", "pkg/rates.py", "tests/test_invoice.py",
    ]
    matches, truncated = find_text(repo, "return tax(")
    assert [(m.file, m.line, m.symbol) for m in matches] == [("pkg/invoice.py", 7, "total")]
    assert not truncated


def test_search_is_case_insensitive_and_reports_the_enclosing_symbol(repo):
    (match,), _ = find_text(repo, "AMOUNT * 1.1")
    assert (match.file, match.line, match.symbol) == ("pkg/rates.py", 6, "tax")
    (module_level,), _ = find_text(repo, "from pkg.rates")
    assert module_level.symbol == "(module level)"
    assert find_text(repo, "AMOUNT * 1.1", ignore_case=False)[0] == []


def test_regex_search_and_the_limit(repo):
    matches, truncated = find_text(repo, r"def \w+\(", regex=True)
    assert [(m.file, m.symbol) for m in matches] == [
        ("pkg/invoice.py", "total"), ("pkg/rates.py", "tax"),
        ("pkg/rates.py", "discount"), ("tests/test_invoice.py", "test_total"),
    ]
    limited, cut = find_text(repo, r"def \w+\(", regex=True, limit=2)
    assert len(limited) == 2 and cut and not truncated


def test_bad_searches_are_reported_clearly(repo, tmp_path):
    with pytest.raises(LabelingError, match="some text"):
        find_text(repo, "")
    with pytest.raises(LabelingError, match="regular expression"):
        find_text(repo, "(", regex=True)
    with pytest.raises(LabelingError):
        find_text(tmp_path / "nowhere", "x")


def test_symbols_in_a_file(repo):
    symbols = symbols_in_file(repo, "pkg\\rates.py")
    assert [(s.qualname, s.start_line, s.end_line) for s in symbols] == [
        ("tax", 4, 6), ("discount", 9, 11),
    ]
    with pytest.raises(LabelingError, match="not an indexed Python file"):
        symbols_in_file(repo, ".venv/lib/x.py")


def test_show_range_gives_numbered_lines_and_an_anchor_the_validator_accepts(repo):
    view = show_range(repo, "pkg/invoice.py", 5, 7)
    assert view.lines[0] == (5, "def total(amount):") and len(view.lines) == 3
    assert view.suggestion == {"file": "pkg/invoice.py", "start_line": 5, "end_line": 7,
                               "anchor": "def total(amount):"}


@pytest.mark.parametrize(
    ("rel", "start", "end", "message"),
    [("pkg/nope.py", 1, 2, "not an indexed"), ("pkg/invoice.py", 0, 2, "not inside"),
     ("pkg/invoice.py", 5, 99, "not inside"), ("pkg/invoice.py", 7, 5, "not inside")],
)
def test_show_range_rejects_bad_ranges(repo, rel, start, end, message):
    with pytest.raises(LabelingError, match=message):
        show_range(repo, rel, start, end)