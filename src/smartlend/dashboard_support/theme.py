"""Visual identity: palette, CSS and small HTML helpers. Presentation only; no business logic."""
from __future__ import annotations

import html

import streamlit as st

NAVY, BLUE, TEAL, SLATE = "#0B2545", "#0B5ED7", "#13A89E", "#5B6B7F"
LIGHT, BORDER = "#F3F6FB", "#E1E7F0"
GOOD, WARN, BAD, GREY = "#1E8E5A", "#B97A00", "#D64545", "#9AA7B8"

BAND_COLOR = {"low": GOOD, "medium": WARN, "high": BAD}
TIER_COLOR = {"tier_1": BAD, "tier_2": WARN, "tier_3": BLUE, "none": GREY}

_CSS = """
<style>
.block-container {padding-top:1.4rem; padding-bottom:2rem; max-width:1320px;}
footer {visibility:hidden;}
[data-testid="stSidebar"] {background:__LIGHT__; border-right:1px solid __BORDER__;}
h1 {color:__NAVY__; font-weight:700; letter-spacing:-0.01em; margin-bottom:0.2rem;}
h2, h3, h4 {color:__NAVY__; font-weight:650;}
.sl-card {background:#fff; border:1px solid __BORDER__; border-radius:12px; padding:14px 16px;
          box-shadow:0 1px 2px rgba(11,37,69,.05); height:100%;}
.sl-kpi-label {font-size:.74rem; color:__SLATE__; text-transform:uppercase; letter-spacing:.05em; font-weight:600;}
.sl-kpi-value {font-size:1.6rem; font-weight:700; color:__NAVY__; line-height:1.3;}
.sl-kpi-sub {font-size:.78rem; color:__SLATE__; min-height:1.1em;}
.sl-banner {border-radius:12px; padding:16px 20px; color:#fff; margin-bottom:10px;}
.sl-banner-title {font-size:1.25rem; font-weight:700;}
.sl-banner-sub {font-size:.95rem; opacity:.95; margin-top:2px;}
.sl-badge {display:inline-block; padding:2px 10px; border-radius:999px; color:#fff; font-size:.75rem;
           font-weight:700; letter-spacing:.04em;}
.sl-hero {background:linear-gradient(120deg,__NAVY__ 0%,#134A8E 100%); color:#fff; border-radius:16px;
          padding:28px 32px;}
.sl-hero h2 {color:#fff; margin:0 0 6px 0;}
.sl-hero p {color:#D6E2F3; margin:0; max-width:780px;}
.sl-disclaimer {background:#FFF8E5; border:1px solid #F1DFA6; color:#6B5300; border-radius:8px;
                padding:6px 12px; font-size:.8rem; margin:4px 0 14px 0;}
.sl-brand {font-weight:800; font-size:1.25rem; color:__NAVY__; letter-spacing:-0.01em;}
.sl-brand span {color:__BLUE__;}
.sl-pill {display:flex; align-items:center; gap:6px; font-size:.78rem; color:__SLATE__; margin-top:2px;}
.sl-dot {width:8px; height:8px; border-radius:50%; display:inline-block;}
[data-testid="stMetric"] {background:#fff; border:1px solid __BORDER__; border-radius:12px; padding:10px 14px;}
button[kind="primary"] {border-radius:8px; font-weight:600;}
</style>
"""

_TOKENS = {"__NAVY__": NAVY, "__BLUE__": BLUE, "__SLATE__": SLATE, "__LIGHT__": LIGHT, "__BORDER__": BORDER}


def esc(x) -> str:
    """HTML-escape any text before it goes into an unsafe_allow_html block."""
    return html.escape(str(x), quote=True)


def css() -> str:
    out = _CSS
    for token, value in _TOKENS.items():
        out = out.replace(token, value)
    return out


def apply_theme() -> None:
    st.markdown(css(), unsafe_allow_html=True)


def brand_html() -> str:
    return '<div class="sl-brand">Smart<span>Lend</span></div>'


def status_pill(ok: bool, detail: str) -> str:
    color = GOOD if ok else BAD
    label = "API connected" if ok else "API offline"
    return (f'<div class="sl-pill"><span class="sl-dot" style="background:{color}"></span>{esc(label)}</div>'
            f'<div class="sl-pill" style="font-size:.7rem">{esc(detail[:90])}</div>')