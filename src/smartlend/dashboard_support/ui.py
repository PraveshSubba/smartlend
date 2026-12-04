"""Shared Streamlit UI helpers: page header, API client, cached queries, sidebar filters."""
from __future__ import annotations

import streamlit as st

from smartlend.dashboard_support import queries
from smartlend.dashboard_support.api_client import ApiClient, ApiError
from smartlend.dashboard_support.constants import DISCLAIMER, VEHICLE_CATEGORIES
from smartlend.dashboard_support.theme import apply_theme, brand_html, esc, status_pill


@st.cache_resource
def api_client() -> ApiClient:
    return ApiClient()


@st.cache_data(ttl=30, show_spinner=False)
def api_status() -> tuple[bool, str]:
    try:
        info = ApiClient().ready()
        return True, f"{info['credit_model']} | {info['early_warning_model']}"
    except ApiError as exc:
        return False, str(exc).splitlines()[0]


def page_header(title: str, icon: str, subtitle: str = "", show_title: bool = True) -> None:
    """Must be the first Streamlit call on every page."""
    st.set_page_config(page_title=f"SmartLend | {title}", page_icon=icon, layout="wide",
                       initial_sidebar_state="expanded")
    apply_theme()
    st.sidebar.markdown(brand_html(), unsafe_allow_html=True)
    ok, detail = api_status()
    st.sidebar.markdown(status_pill(ok, detail), unsafe_allow_html=True)
    st.sidebar.divider()
    if show_title:
        st.title(title)
        if subtitle:
            st.caption(subtitle)
    st.markdown(f'<div class="sl-disclaimer">{esc(DISCLAIMER)}</div>', unsafe_allow_html=True)


@st.cache_data(ttl=600, show_spinner=False)
def cached(fn_name: str, *args):
    """Run a function from queries.py with caching. Arguments must be hashable (tuples, dates, strings)."""
    return getattr(queries, fn_name)(*args)


def sidebar_filters() -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Branch and vehicle-category filters, returned as hashable tuples."""
    st.sidebar.markdown("**Filters**")
    branches = cached("list_branches")
    names = st.sidebar.multiselect("Branch", branches["branch_name"].tolist())
    cats = st.sidebar.multiselect("Vehicle category", VEHICLE_CATEGORIES)
    ids = tuple(branches.loc[branches["branch_name"].isin(names), "branch_id"].astype(int).tolist())
    return ids, tuple(cats)