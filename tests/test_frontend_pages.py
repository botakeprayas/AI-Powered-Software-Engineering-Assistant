from pathlib import Path

import httpx
import pytest
from api_helpers import open_api
from impact_e2e_helpers import edit_diff
from memory_service_helpers import QUESTION
from streamlit.testing.v1 import AppTest

from frontend.client import ApiClient
from services.llm_service import MockLLM

FRONT = Path(__file__).resolve().parents[1] / "frontend"
RATES_LINE = "    return round(amount * (1 + TAX_RATE), 3)"


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("QA_MIN_COSINE", "-1")
    monkeypatch.setenv("EVAL_LOG_PATH", str(tmp_path / "log.jsonl"))


@pytest.fixture
def api(tmp_path):
    with open_api(tmp_path, llm=MockLLM(), allow_mock=True) as handle:
        yield handle


def page(name, client):
    at = AppTest.from_file(str(FRONT / name), default_timeout=90)
    at.session_state["_client_override"] = ApiClient(http=client)
    return at


def indexed(api):
    return api.ingest(api.sample_repo()).json()["repo"]["id"]


def make_stale(root):
    rates = root / "pricing" / "rates.py"
    rates.write_text(rates.read_text(encoding="utf-8") + "\nEXTRA = 1\n", encoding="utf-8")


def test_every_page_renders_without_errors_before_anything_is_indexed(api):
    titles = {
        "main.py": "AI Software Engineering Assistant", "pages/1_Search.py": "Search",
        "pages/2_Chat.py": "Chat", "pages/3_Graph.py": "Dependency graph",
        "pages/4_Impact.py": "Change impact", "pages/5_Evaluation.py": "Evaluation",
    }
    for name, title in titles.items():
        at = page(name, api.client).run()
        assert not at.exception, (name, [e.value for e in at.exception])
        assert [t.value for t in at.title] == [title]


def test_home_indexes_a_folder_through_the_api(api):
    root = api.sample_repo()
    at = page("main.py", api.client).run()
    at.text_input(key="ingest_path").set_value(str(root))
    at.button(key="ingest_go").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Indexed" in s.value for s in at.success)
    assert any("Symbols:" in c.value for c in at.code)
    listed = api.client.get("/v1/repos").json()
    assert len(listed) == 1 and listed[0]["version_label"]
    assert len(at.dataframe) >= 1


def test_home_explains_an_unreachable_api_instead_of_crashing(api):
    def refuse(request):
        raise httpx.ConnectError("refused")

    dead = httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(refuse))
    at = AppTest.from_file(str(FRONT / "main.py"), default_timeout=90)
    at.session_state["_client_override"] = ApiClient(http=dead)
    at.run()
    assert not at.exception and [t.value for t in at.title]
    assert any("Cannot reach the API" in e.value for e in at.error)
    assert any("uvicorn api.main:create" in i.value for i in at.info)


def test_search_shows_hits_and_the_version_searched(api):
    indexed(api)
    at = page("pages/1_Search.py", api.client).run()
    at.text_input(key="search_query").set_value("how is sales tax applied").run()
    at.button(key="search_go").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(c.value.startswith("Searched version files:") for c in at.caption)
    assert len(at.dataframe) >= 1


def test_search_warns_when_the_index_is_stale(api):
    root = api.sample_repo()
    repo_id = api.ingest(root).json()["repo"]["id"]
    make_stale(root)
    at = page("pages/1_Search.py", api.client)
    at.session_state["repo_id"] = repo_id
    at.run()
    at.text_input(key="search_query").set_value("tax").run()
    at.button(key="search_go").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(w.value.startswith("STALE INDEX") for w in at.warning)


def test_chat_shows_the_version_citations_and_history(api):
    repo_id = indexed(api)
    at = page("pages/2_Chat.py", api.client).run()
    at.text_area(key="chat_question").set_value(QUESTION).run()
    at.checkbox(key="chat_judge").set_value(False)
    at.button(key="chat_ask").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Facts from the code" in m.value for m in at.markdown)
    assert any(c.value.startswith("Based on version files:") for c in at.caption)
    assert len(at.dataframe) >= 2  # citations and history
    assert any("based on the content that is indexed now" in s.value for s in at.success)
    assert len(api.client.get(f"/v1/repos/{repo_id}/answers").json()) == 1


def test_a_refusal_is_a_warning_not_an_error(api):
    root = api.sample_repo()
    repo_id = api.ingest(root).json()["repo"]["id"]
    make_stale(root)
    at = page("pages/2_Chat.py", api.client)
    at.session_state["repo_id"] = repo_id
    at.run()
    at.selectbox(key="chat_policy").select("refuse while the index is stale")
    at.text_area(key="chat_question").set_value(QUESTION).run()
    at.button(key="chat_ask").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("answer_blocked" in w.value for w in at.warning)
    assert not at.error


def test_graph_page_separates_confirmed_from_inferred(api):
    indexed(api)
    at = page("pages/3_Graph.py", api.client).run()
    at.text_input(key="graph_q").set_value("apply_tax").run()
    assert not at.exception, [e.value for e in at.exception]
    headings = [s.value for s in at.subheader]
    assert "Known dependents (every link confirmed)" in headings
    assert "Possible callers (uncertain, NOT confirmed)" in headings
    assert "Inferred dependents (at least one uncertain link)" in headings
    assert len(at.dataframe) >= 3


def test_impact_page_shows_the_heuristic_disclaimer_and_both_lists(api):
    indexed(api)
    diff = edit_diff("pricing/rates.py", 8, RATES_LINE)
    at = page("pages/4_Impact.py", api.client).run()
    at.text_area(key="impact_diff").set_value(diff).run()
    at.checkbox(key="impact_git").set_value(False)
    at.checkbox(key="impact_ruff").set_value(False)
    at.button(key="impact_go").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("not probabilities" in w.value for w in at.warning)
    headings = [s.value for s in at.subheader]
    assert "Known dependencies (confirmed edges)" in headings
    assert "Inferred impacts (not confirmed)" in headings
    assert any(c.value.startswith("pytest ") for c in at.code)


def test_a_diff_that_changes_nothing_is_reported_without_crashing_the_page(api):
    indexed(api)
    at = page("pages/4_Impact.py", api.client).run()
    at.text_area(key="impact_diff").set_value("   x ").run()
    at.checkbox(key="impact_git").set_value(False)
    at.checkbox(key="impact_ruff").set_value(False)
    at.button(key="impact_go").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("not probabilities" in w.value for w in at.warning)