"""Reusable Streamlit and Plotly building blocks. Presentation only; no business logic."""
from __future__ import annotations

import inspect

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from smartlend.dashboard_support.theme import BAD, BAND_COLOR, BLUE, BORDER, GOOD, NAVY, TEAL, WARN, esc

_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters


def show(fig: go.Figure) -> None:
    """Render a Plotly figure full width, on both old and new Streamlit versions."""
    if _HAS_WIDTH:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


# ---------- cards
def kpi_card_html(label: str, value: str, sub: str = "", accent: str = BLUE) -> str:
    return (f'<div class="sl-card" style="border-left:4px solid {accent}">'
            f'<div class="sl-kpi-label">{esc(label)}</div><div class="sl-kpi-value">{esc(value)}</div>'
            f'<div class="sl-kpi-sub">{esc(sub)}</div></div>')


def kpi_row(items: list[dict]) -> None:
    for col, item in zip(st.columns(len(items)), items):
        col.markdown(kpi_card_html(**item), unsafe_allow_html=True)


def band_badge_html(band: str) -> str:
    return f'<span class="sl-badge" style="background:{BAND_COLOR[band]}">{esc(band.upper())}</span>'


def risk_banner(band: str, headline: str, sub: str) -> None:
    st.markdown(f'<div class="sl-banner" style="background:{BAND_COLOR[band]}">'
                f'<div class="sl-banner-title">{esc(headline)}</div><div class="sl-banner-sub">{esc(sub)}</div></div>',
                unsafe_allow_html=True)


# ---------- charts
def style_fig(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=50, b=10), paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Segoe UI, Inter, sans-serif", size=13, color=NAVY), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0), hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(showgrid=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor=BORDER, zeroline=False)
    return fig


def line_fig(df: pd.DataFrame, x: str, series: dict[str, str], title: str, suffix: str = "",
             hlines: list[tuple[float, str, str]] | None = None) -> go.Figure:
    """series maps a legend label to a column. hlines is a list of (y, colour, label)."""
    fig = go.Figure()
    for (label, col), color in zip(series.items(), [BLUE, BAD, TEAL, WARN]):
        fig.add_trace(go.Scatter(x=df[x], y=df[col], name=label, mode="lines+markers" if len(df) < 25 else "lines",
                                 line=dict(width=2.5, color=color)))
    for y, color, label in hlines or []:
        fig.add_hline(y=y, line_dash="dash", line_color=color, annotation_text=label, annotation_position="top left")
    fig.update_layout(title=title, yaxis_ticksuffix=suffix)
    return style_fig(fig)


def bar_fig(df: pd.DataFrame, x: str, y: str, title: str, color: str = BLUE, suffix: str = "",
            horizontal: bool = False, decimals: int = 2) -> go.Figure:
    vals = df[y]
    labels = [f"{v:.{decimals}f}{suffix}" if pd.notna(v) else "" for v in vals]
    if horizontal:
        fig = go.Figure(go.Bar(x=vals, y=df[x], orientation="h", marker_color=color, text=labels,
                               textposition="outside", cliponaxis=False))
        fig.update_yaxes(autorange="reversed")
    else:
        fig = go.Figure(go.Bar(x=df[x], y=vals, marker_color=color, text=labels, textposition="outside",
                               cliponaxis=False))
    fig.update_layout(title=title)
    return style_fig(fig, legend=False)


def scatter_fig(df: pd.DataFrame, x: str, y: str, size: str, color: str, hover: str, title: str) -> go.Figure:
    fig = px.scatter(df, x=x, y=y, size=size, color=color, hover_name=hover, size_max=28,
                     color_discrete_sequence=[BLUE, TEAL, WARN, BAD, "#7A5AF8"])
    fig.update_layout(title=title)
    return style_fig(fig, height=420)


def pd_gauge(pd_value: float, t_medium: float, t_high: float) -> go.Figure:
    """Probability of default on a bar, with the low / medium / high zones shaded."""
    axis_max = 0.5 if pd_value <= 0.5 else 1.0
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=100 * pd_value, number={"suffix": "%", "valueformat": ".1f"},
        gauge={"axis": {"range": [0, 100 * axis_max], "ticksuffix": "%"},
               "bar": {"color": NAVY, "thickness": 0.3},
               "steps": [{"range": [0, 100 * t_medium], "color": "#CDEBDD"},
                         {"range": [100 * t_medium, 100 * t_high], "color": "#F7E3A6"},
                         {"range": [100 * t_high, 100 * axis_max], "color": "#F2C0C0"}]}))
    fig = style_fig(fig, height=240, legend=False)
    fig.update_layout(margin=dict(l=20, r=20, t=30, b=10))
    return fig


def reasons_chart(increases: list[dict], reduces: list[dict]) -> go.Figure:
    """Horizontal bars of SHAP effects: red pushes the risk up, green pulls it down."""
    items = sorted(increases + reduces, key=lambda i: i["effect_log_odds"])
    fig = go.Figure(go.Bar(
        x=[i["effect_log_odds"] for i in items],
        y=[f"{esc(i['label'])}: {esc(i['display_value'])}" for i in items], orientation="h",
        marker_color=[BAD if i["effect_log_odds"] > 0 else GOOD for i in items],
        hovertemplate="%{y}<br>effect %{x:+.2f} log-odds<extra></extra>"))
    fig.update_layout(xaxis_title="Effect on log-odds of default (right = higher risk)")
    return style_fig(fig, height=max(300, 34 * len(items) + 90), legend=False)


def tier_fig(counts: dict[str, int], labels: dict[str, str], colors: dict[str, str]) -> go.Figure:
    keys = list(counts)
    fig = go.Figure(go.Bar(x=[labels[k] for k in keys], y=[counts[k] for k in keys],
                           marker_color=[colors[k] for k in keys], text=[f"{counts[k]:,}" for k in keys],
                           textposition="outside", cliponaxis=False))
    fig.update_layout(title="Accounts by tier")
    return style_fig(fig, legend=False)