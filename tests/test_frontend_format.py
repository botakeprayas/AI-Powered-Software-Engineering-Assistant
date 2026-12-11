import pytest

from frontend.client import ApiClientError
from frontend.format import (
    available_groups,
    available_metrics,
    citation_rows,
    comparison_rows,
    dependent_rows,
    error_text,
    fmt_stat,
    freshness_kind,
    history_rows,
    hit_rows,
    ingest_lines,
    relation_rows,
    summary_table,
    version_text,
)
from frontend.settings import FrontendSettings, load_frontend_settings


def test_error_text_includes_field_problems_and_the_request_id():
    plain = ApiClientError(404, "repo_not_found", "There is no repository.", "abc123")
    assert error_text(plain) == "There is no repository. [repo_not_found, request abc123]"
    details = [{"field": "query", "message": "too short"}]
    invalid = ApiClientError(422, "validation_error", "Not valid.", "r1", details)
    assert "query: too short" in error_text(invalid)
    assert error_text(ApiClientError(0, "timeout", "Slow.")) == "Slow. [timeout]"


@pytest.mark.parametrize(
    ("status", "kind"),
    [("fresh", "success"), ("behind", "info"), ("stale", "error"), ("not_indexed", "warning"),
     ("weird", "warning")],
)
def test_freshness_kinds(status, kind):
    assert freshness_kind(status) == kind


def test_version_text_and_ingest_summary():
    version = {"label": "abc123def456+dirty", "indexed_at": "2026-11-01T10:00:00+00:00",
               "branch": "main"}
    assert version_text(version) == (
        "version abc123def456+dirty (indexed 2026-11-01T10:00:00+00:00, branch main)"
    )
    assert version_text(None) == "no indexed version"
    counts = {"added": 1, "modified": 2, "deleted": 0, "renamed": 0, "unchanged": 9}
    result = {
        "version": version, "changes": {"counts": counts},
        "symbols_extracted": 4, "files_extracted": 3, "symbols_total": 15, "embedded": 4,
        "reused": 11, "removed": 0, "graph_mode": "partial", "graph_reason": "bodies only",
        "notes": ["n1"], "warnings": ["w1"],
    }
    text = "\n".join(ingest_lines(result))
    assert "Files: 1 added, 2 modified" in text and "Embeddings: 4 computed, 11 reused" in text
    assert "Graph: partial - bodies only" in text and "Warning: w1" in text


def test_table_rows_keep_certainty_and_version_visible():
    hit = {"rank": 1, "file": "a.py", "start_line": 3, "end_line": 9, "qualname": "f",
           "kind": "function", "semantic_score": 0.4567, "keyword_rank": None}
    assert hit_rows([hit]) == [{"rank": 1, "where": "a.py:3-9", "symbol": "f", "kind": "function",
                                "semantic": "0.457", "keyword rank": "-"}]
    rel = {"certainty": "uncertain", "kind": "calls", "source_label": "g", "target_label": "f",
           "file": "b.py", "line": 7, "reason": "unknown type"}
    assert relation_rows([rel])[0]["certainty"] == "UNCERTAIN"
    cite = {"id": "E1", "location": "a.py:3-9", "symbol": "f", "version": "abc", "commit": None,
            "valid": None}
    assert citation_rows([cite])[0]["commit"] == "-" and citation_rows([cite])[0]["valid"] == "-"
    old = {"id": 1, "asked_at": "t", "question": "q", "status": "answered", "version_label": "v",
           "outdated": True, "freshness": "fresh"}
    assert history_rows([old])[0]["state"] == "OUTDATED"
    dep = {"label": "g", "file": "b.py", "kind": "function", "depth": 2, "why": "calls f"}
    assert dependent_rows([dep])[0]["depth"] == 2


def test_summary_and_comparison_tables_never_invent_verdict_words():
    b2_stat = {"mean": 0.5, "low": 0.25, "high": 0.75, "n": 5}
    summary = {
        "B2": {"all": {"_n_items": 5, "recall@5": b2_stat}},
        "B4": {"all": {"_n_items": 5, "recall@5": {"mean": 0.6, "n": 1}, "mrr": {"mean": 0.4}}},
    }
    assert available_groups(summary) == ["all"]
    assert available_metrics(summary, "all") == ["mrr", "recall@5"]
    rows = summary_table(summary, ["B2", "B4"], "all", ["recall@5", "mrr"])
    assert rows[0]["recall@5"] == "0.50 [0.25-0.75]" and rows[0]["mrr"] == "-"
    assert rows[1]["recall@5"] == "0.60" and fmt_stat(None) == "-"
    comp = {"primary": True, "first": "B4", "second": "B2", "metric": "recall@5", "group": "all",
            "n": 5, "mean_difference": 0.1, "low": None, "high": None, "excludes_zero": False,
            "wins": ["a"], "losses": [], "ties": 4}
    row = comparison_rows([comp])[0]
    assert row["low"] == "-" and row["interval excludes 0"] is False
    assert "improvement" not in str(row) and "regression" not in str(row)


def test_frontend_settings_validate_the_url_and_hide_the_key(tmp_path):
    env = {"API_URL": "http://api.example.com:8000/", "API_KEY": "k" * 20}
    settings = load_frontend_settings(env)
    assert settings.api_url == "http://api.example.com:8000" and "k" * 20 not in repr(settings)
    assert settings.sends_key_in_clear is True and settings.is_local is False
    local = FrontendSettings(api_url="http://localhost:8000", api_key="k" * 20)
    assert local.sends_key_in_clear is False
    keyfile = tmp_path / "key"
    keyfile.write_text("f" * 20 + "\n", encoding="utf-8")
    assert load_frontend_settings({"API_KEY_FILE": str(keyfile)}).api_key == "f" * 20
    for bad in ({"API_URL": "ftp://x"}, {"API_URL": "nonsense"}, {"API_TIMEOUT_SECONDS": "soon"},
                {"API_KEY": "a", "API_KEY_FILE": "b"}, {"API_KEY_FILE": "no_such_file"}):
        with pytest.raises(ValueError):
            load_frontend_settings(bad)