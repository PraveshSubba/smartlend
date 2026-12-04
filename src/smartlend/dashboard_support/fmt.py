"""Display formatting."""
from __future__ import annotations

import math

from smartlend.dashboard_support.constants import RUPEE


def _bad(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def fmt_pct(p, digits: int = 1) -> str:
    if _bad(p):
        return "n/a"
    if 0 < p < 0.001:
        return "<0.1%"
    return f"{100 * p:.{digits}f}%"


def fmt_cr(x) -> str:
    """Rupees in crore (1 crore = 10,000,000)."""
    return "n/a" if _bad(x) else f"{RUPEE}{x / 1e7:,.2f} cr"


def fmt_int(x) -> str:
    return "n/a" if _bad(x) else f"{int(x):,}"