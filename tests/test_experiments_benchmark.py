import copy
import json

import pytest
from experiments_helpers import RATES, digest_of, good_data, make_repo, write_helper_files
from memory_helpers import commit_all, edit, init_repo, needs_git

from core.experiments.benchmark import (
    check_against_repos,
    check_balance,
    check_labels,
    format_summary,
    load_benchmark,
    parse_benchmark,
    summarize,
)

DIGEST = "a" * 64
NOT_INDEXED = "not an indexed Python file"
NEXT_TO_FILE = "was not found next to the benchmark"
ANCHOR_MISSING = "anchor text was not found"


def edit_item(data, item_id, change):
    data = copy.deepcopy(data)
    change(next(item for item in data["items"] if item["id"] == item_id))
    return data


def error_text(result):
    return " | ".join(str(p) for p in result.errors)


def first_evidence(item):
    return item["gold"]["evidence"][0]


def keep_first_evidence_and_fact(item):
    gold = item["gold"]
    gold.update(evidence=[gold["evidence"][0]], required_facts=[gold["required_facts"][0]])


def keep_first_evidence(item):
    item["gold"].update(evidence=[item["gold"]["evidence"][0]])


def add_second_file_to_single_file(item):
    item["gold"]["evidence"].append(
        {"id": "g2", "file": "pkg/invoice.py", "start_line": 7, "end_line": 7}
    )


def add_evidence_to_unanswerable(item):
    item["gold"].update(
        evidence=[{"id": "g1", "file": "pkg/rates.py", "start_line": 4, "end_line": 6}]
    )


def test_a_well_formed_benchmark_parses_without_problems():
    result = parse_benchmark(good_data(DIGEST))
    assert result.ok and result.problems == []
    bench = result.benchmark
    assert [i.id for i in bench.items] == ["q001", "q002", "q003", "q004", "q005", "q006"]
    assert bench.item("q002").category == "cross_file"
    assert not bench.item("q004").answerable and bench.item("q001").answerable
    assert bench.item("q005").debug.root_cause.start_line == 6
    assert bench.item("q006").impact.affected_tests == ("tests/test_invoice.py::test_total",)
    assert [i.id for i in bench.items_in("test")] == ["q002", "q003", "q004", "q006"]


def test_the_summary_counts_items_by_category_split_and_repository():
    bench = parse_benchmark(good_data(DIGEST)).benchmark
    summary = summarize(bench)
    assert summary["items"] == 6 and summary["verified"] == 6
    assert summary["by_category"] == {
        "cross_file": 1, "debugging": 1, "dependency": 1, "impact": 1,
        "single_file": 1, "unanswerable": 1,
    }
    assert summary["by_split"] == {"dev": 2, "test": 4} and summary["by_repo"] == {"toy": 6}
    assert summary["unanswerable_kinds"] == {"plausible_but_absent": 1}
    assert "Items: 6 (verified 6, not verified 0)" in format_summary(bench)


def test_each_split_has_its_own_digest_that_changes_only_when_its_items_change():
    base = parse_benchmark(good_data(DIGEST)).benchmark.digests
    again = parse_benchmark(good_data(DIGEST)).benchmark.digests
    assert base == again and set(base) == {"dev", "test"}
    assert all(len(value) == 64 for value in base.values())
    new_test_question = "Where does the invoice tax come from?"
    changed_test = edit_item(
        good_data(DIGEST), "q002", lambda i: i.update(question=new_test_question)
    )
    after = parse_benchmark(changed_test).benchmark.digests
    assert after["dev"] == base["dev"] and after["test"] != base["test"]
    new_dev_question = "What does the tax function give back?"
    changed_dev = edit_item(
        good_data(DIGEST), "q001", lambda i: i.update(question=new_dev_question)
    )
    after = parse_benchmark(changed_dev).benchmark.digests
    assert after["test"] == base["test"] and after["dev"] != base["dev"]


ERROR_CASES = [
    ("q001", lambda i: i.pop("question"), "question: is required"),
    ("q001", lambda i: i.update(category="essay"), "must be one of"),
    ("q001", lambda i: i.update(split="train"), "must be one of"),
    ("q001", lambda i: i.update(repo="other"), "unknown repository"),
    ("q001", lambda i: i.update(question="Why?"), "too short"),
    ("q001", lambda i: i.update(question="TODO write the question here"), "TODO placeholder"),
    ("q001", lambda i: first_evidence(i).update(end_line=3), "start_line <= end_line"),
    ("q001", lambda i: first_evidence(i).update(file="../secret.py"), "unsafe path"),
    ("q001", lambda i: first_evidence(i).update(file="C:/x.py"), "unsafe path"),
    ("q001", lambda i: i["gold"]["required_facts"][0].update(evidence=["g9"]), "unknown evidence"),
    ("q001", lambda i: i["gold"].update(required_facts=[]), "required_facts"),
    ("q001", add_second_file_to_single_file, "single_file"),
    ("q002", lambda i: i.update(id="q001"), "duplicate"),
    ("q002", keep_first_evidence_and_fact, "cross_file"),
    ("q003", keep_first_evidence, "dependency"),
    ("q004", add_evidence_to_unanswerable, "unanswerable"),
    ("q004", lambda i: i["gold"].pop("absence_check"), "absence_check: is required"),
    ("q005", lambda i: i.pop("debug"), "debug"),
    ("q006", lambda i: i.pop("impact"), "impact"),
    ("q006", lambda i: i["impact"].update(affected_files=[], affected_tests=[]), "affected"),
    ("q001", lambda i: i["label"].pop("verified_by"), "verified_by: is required"),
]


@pytest.mark.parametrize(("item_id", "change", "expected"), ERROR_CASES)
def test_structural_and_category_errors_are_reported(item_id, change, expected):
    result = parse_benchmark(edit_item(good_data(DIGEST), item_id, change))
    assert not result.ok and result.benchmark is None
    assert expected in error_text(result)


def test_top_level_errors():
    data = good_data(DIGEST)
    data["benchmark_version"] = 2
    assert "benchmark_version" in error_text(parse_benchmark(data))
    assert "needs a commit or a tree_digest" in error_text(parse_benchmark(good_data()))
    assert "full lower-case commit hash" in error_text(parse_benchmark(good_data("", "abc")))
    assert "64 hex" in error_text(parse_benchmark(good_data("xyz")))
    assert "must be an object" in error_text(parse_benchmark([]))


def test_warnings_do_not_make_a_benchmark_invalid():
    question = "Where does the total_amount tax come from in the invoice?"
    data = edit_item(good_data(DIGEST), "q002",
                     lambda i: i.update(phrasing="paraphrase", question=question))
    data = edit_item(data, "q003", lambda i: i.update(question=question))
    result = parse_benchmark(data)
    text = " | ".join(str(p) for p in result.warnings)
    assert result.ok and "identifier" in text and "appears 2 times" in text


def test_unverified_or_non_blind_gold_is_a_warning_normally_and_an_error_when_strict():
    data = edit_item(good_data(DIGEST), "q001",
                     lambda i: i["label"].update(verified=False, method="tool_assisted"))
    data = edit_item(data, "q002", lambda i: i["label"].update(blind_to_system_output=False))
    bench = parse_benchmark(data).benchmark
    assert {p.severity for p in check_labels(bench)} == {"warning"}
    strict = check_labels(bench, strict=True)
    assert {p.severity for p in strict} == {"error"} and len(strict) == 2
    assert any("not verified" in p.message for p in strict)
    assert any("after seeing system output" in p.message for p in strict)


def test_thin_categories_are_flagged():
    bench = parse_benchmark(good_data(DIGEST)).benchmark
    text = " | ".join(p.message for p in check_balance(bench))
    assert "single_file: no items" in text and "cross_file: only 1 item(s)" in text


@pytest.fixture
def world(tmp_path):
    root = make_repo(tmp_path / "toy")
    base = tmp_path / "bench"
    base.mkdir()
    write_helper_files(base)
    return root, base, digest_of(root)


def check(data, root, base):
    bench = parse_benchmark(data).benchmark
    assert bench is not None
    return check_against_repos(bench, {"toy": root}, base)


def test_a_matching_repository_version_gives_no_problems(world):
    root, base, digest = world
    assert check(good_data(digest), root, base) == []


def test_a_changed_repository_is_detected_by_the_tree_digest(world):
    root, base, digest = world
    changed = RATES.replace("1.1", "1.2")
    (root / "pkg" / "rates.py").write_text(changed, encoding="utf-8", newline="\n")
    problems = check(good_data(digest), root, base)
    assert any("tree digest differs" in p.message for p in problems)


RANGE_CASES = [
    ("q001", lambda i: first_evidence(i).update(end_line=99), "beyond the end"),
    ("q001", lambda i: first_evidence(i).update(anchor="return amount * 9.9"), ANCHOR_MISSING),
    ("q001", lambda i: first_evidence(i).update(file="pkg/missing.py"), NOT_INDEXED),
    ("q001", lambda i: first_evidence(i).update(file="README.md"), NOT_INDEXED),
    ("q005", lambda i: i["debug"]["root_cause"].update(anchor="not in these lines"),
     ANCHOR_MISSING),
    ("q006", lambda i: i["impact"].update(affected_files=["pkg/nope.py"]), NOT_INDEXED),
    ("q006", lambda i: i["impact"].update(affected_tests=["tests/nope.py::test_x"]), NOT_INDEXED),
    ("q006", lambda i: i["impact"].update(diff_file="nope.diff"), NEXT_TO_FILE),
    ("q005", lambda i: i["debug"].update(gold_patch_file="nope.diff"), NEXT_TO_FILE),
]


@pytest.mark.parametrize(("item_id", "change", "expected"), RANGE_CASES)
def test_gold_locations_and_helper_files_are_checked_against_the_real_version(
    world, item_id, change, expected
):
    root, base, digest = world
    problems = check(edit_item(good_data(digest), item_id, change), root, base)
    assert expected in " | ".join(p.message for p in problems if p.severity == "error")


def test_a_missing_anchor_is_a_warning_and_a_missing_folder_is_an_error(world):
    root, base, digest = world
    data = edit_item(good_data(digest), "q001", lambda i: first_evidence(i).pop("anchor"))
    problems = check(data, root, base)
    assert [p.severity for p in problems] == ["warning"] and "no anchor" in problems[0].message
    bench = parse_benchmark(good_data(digest)).benchmark
    assert "no folder was given" in check_against_repos(bench, {}, base)[0].message
    gone = check_against_repos(bench, {"toy": base / "nowhere"}, base)
    assert "folder not found" in gone[0].message


@needs_git
def test_a_commit_pin_is_checked_against_head_and_a_clean_tree(tmp_path):
    root = make_repo(tmp_path / "toy")
    base = tmp_path / "bench"
    base.mkdir()
    write_helper_files(base)
    init_repo(root)
    head = commit_all(root, "initial")
    assert check(good_data("", head), root, base) == []
    edit(root, "pkg/rates.py", "0.9", "0.8")
    assert any("uncommitted" in p.message for p in check(good_data("", head), root, base))
    new_head = commit_all(root, "tune")
    problems = check(good_data("", head), root, base)
    assert any("HEAD is" in p.message and new_head[:12] in p.message for p in problems)


def test_loading_problems_become_messages_not_exceptions(tmp_path):
    missing = load_benchmark(tmp_path / "nope.json")
    assert missing.benchmark is None and "could not be read" in str(missing.problems[0])
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert "not valid JSON" in str(load_benchmark(bad).problems[0])
    listy = tmp_path / "list.json"
    listy.write_text("[]", encoding="utf-8")
    assert "must be an object" in error_text(load_benchmark(listy))
    good = tmp_path / "ok.json"
    good.write_text(json.dumps(good_data(DIGEST)), encoding="utf-8-sig")
    assert load_benchmark(good).ok