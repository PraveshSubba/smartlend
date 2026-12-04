"""Shared Streamlit UI helpers: page header, API client, cached queries, sidebar filters."""
from __future__ import annotations

import streamlit as st

from smartlend.dashboard_support import queries
from smartlend.dashboard_support.api_client import ApiClient
from smartlend.dashboard_support.constants import DISCLAIMER, VEHICLE_CATEGORIES


def page_header(title: str, icon: str) -> None:
    st.set_page_config(page_title=f"SmartLend | {title}", page_icon=icon, layout="wide")
    st.title(title)
    st.caption(DISCLAIMER)


@st.cache_resource
def api_client() -> ApiClient:
    return ApiClient()


@st.cache_data(ttl=600, show_spinner=False)
def cached(fn_name: str, *args):
    """Run a function from queries.py with caching. Arguments must be hashable (tuples, dates, strings)."""
    return getattr(queries, fn_name)(*args)


def sidebar_filters() -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Branch and vehicle-category filters, returned as hashable tuples."""
    branches = cached("list_branches")
    names = st.sidebar.multiselect("Branch", branches["branch_name"].tolist())
    cats = st.sidebar.multiselect("Vehicle category", VEHICLE_CATEGORIES)
    ids = tuple(branches.loc[branches["branch_name"].isin(names), "branch_id"].astype(int).tolist())
    return ids, tuple(cats)