"""Root finding for simulation intercepts."""
from __future__ import annotations

from typing import Callable


def bisect_intercept(rate_fn: Callable[[float], float], target: float,
                     lo: float = -10.0, hi: float = 10.0, iters: int = 30) -> float:
    """Find x with rate_fn(x) ~= target, assuming rate_fn is increasing in x."""
    for _ in range(iters):
        mid = (lo + hi) / 2
        if rate_fn(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2