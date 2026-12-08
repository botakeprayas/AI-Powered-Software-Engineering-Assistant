"""Search the indexed version of a repository."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from frontend.format import hit_rows, version_text  # noqa: E402
from frontend.ui import call, get_client, pick_repo  # noqa: E402

st.set_page_config(page_title="Search", page_icon="🔎", layout="wide")
st.title("Search")
client = get_client()
repo = pick_repo(client)
query = st.text_input("What are you looking for?", key="search_query")
left, middle, right = st.columns(3)
mode = left.selectbox("Mode", ["hybrid", "keyword", "semantic"], key="search_mode")
top_k = middle.slider("Results", 1, 20, 5, key="search_k")
with_code = right.checkbox("Show code", key="search_code")
if st.button("Search", type="primary", key="search_go", disabled=not query.strip()):
    with st.spinner("Searching..."):
        result = call(client.search, repo["id"], query, mode, top_k, with_code)
    st.caption(f"Searched {version_text(result['version'])}")
    for warning in result["warnings"]:
        st.warning(warning)
    if not result["hits"]:
        st.info("No results.")
    else:
        st.dataframe(hit_rows(result["hits"]), hide_index=True)
        for hit in result["hits"]:
            if hit["code"]:
                title = f"{hit['rank']}. {hit['qualname']} ({hit['file']}:{hit['start_line']})"
                with st.expander(title):
                    st.code(hit["code"], language="python")