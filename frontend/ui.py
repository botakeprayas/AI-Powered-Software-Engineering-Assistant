"""Shared Streamlit helpers. Every page calls the API through the client from get_client()."""

from __future__ import annotations

import streamlit as st

from frontend.client import ApiClient, ApiClientError
from frontend.format import error_text
from frontend.settings import load_frontend_settings


@st.cache_resource(show_spinner=False)
def _make_client(url: str, key: str, timeout: float, long_timeout: float) -> ApiClient:
    return ApiClient(url, key, timeout=timeout, long_timeout=long_timeout)


def get_client() -> ApiClient:
    override = st.session_state.get("_client_override")  # used by the page tests
    if override is not None:
        return override
    try:
        settings = load_frontend_settings()
    except ValueError as exc:
        st.error(f"Configuration problem: {exc}")
        st.stop()
    if settings.sends_key_in_clear:
        st.sidebar.warning("The API key is sent over plain HTTP to another machine. Use HTTPS.")
    st.sidebar.caption(f"API: {settings.api_url}")
    return _make_client(settings.api_url, settings.api_key, settings.timeout,
                        settings.long_timeout)


def show_error(exc: ApiClientError) -> None:
    show = st.warning if exc.status == 409 else st.error  # 409: a refusal, not a failure
    show(error_text(exc))


def call(function, *args, **kwargs):
    """Call the API. On failure show the error and stop the page."""
    try:
        return function(*args, **kwargs)
    except ApiClientError as exc:
        show_error(exc)
        st.stop()


def pick_repo(client: ApiClient) -> dict:
    """The repository chooser in the sidebar. Stops the page if none is indexed."""
    repos = call(client.list_repos)
    if not repos:
        st.info("No repository is registered yet. Open the Home page and index a folder.")
        st.stop()
    by_id = {r["id"]: r for r in repos}
    ids = list(by_id)
    current = st.session_state.get("repo_id")
    chosen = st.sidebar.selectbox(
        "Repository", ids, index=ids.index(current) if current in ids else 0,
        format_func=lambda i: f"{by_id[i]['name']} ({by_id[i]['version_label'] or 'not indexed'})",
    )
    st.session_state["repo_id"] = chosen
    return by_id[chosen]