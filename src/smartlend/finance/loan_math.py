"""Core loan arithmetic. Pure functions: no I/O, no randomness."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _validate(principal: float, annual_rate_pct: float, tenure_months: int) -> None:
    if principal <= 0:
        raise ValueError("principal must be positive")
    if annual_rate_pct < 0:
        raise ValueError("annual_rate_pct cannot be negative")
    if tenure_months <= 0:
        raise ValueError("tenure_months must be positive")


def emi_reducing(principal: float, annual_rate_pct: float, tenure_months: int) -> float:
    """EMI for a reducing-balance loan. Rate is a percentage"""
    _validate(principal, annual_rate_pct, tenure_months)
    r = annual_rate_pct / 100 / 12

    if r == 0:
        return principal / tenure_months
    
    growth = (1 + r) ** tenure_months
    return principal * r * growth / (growth - 1)


def emi_flat(principal: float, flat_rate_pct: float, tenure_months: int) -> float:
    """EMI when interest is charged flat on the original principal."""
    _validate(principal, flat_rate_pct, tenure_months)
    total_interest = principal * (flat_rate_pct / 100) * (tenure_months / 12)
    return (principal + total_interest) / tenure_months


def ltv(loan_amount: float, vehicle_value: float) -> float:
    """Loan-to-value ratio as a fraction."""
    if vehicle_value <= 0:
        raise ValueError("vehicle_value must be positive")
    return loan_amount / vehicle_value


def emi_to_income(emi: float, monthly_income: float) -> float:
    """EMI as a fraction of monthly income."""

    if monthly_income <= 0:
        raise ValueError("monthly_income must be positive")
    return emi / monthly_income

def emi_reducing_vec(principal, annual_rate_pct, tenure_months):
    """Vectorised EMI (numpy arrays). Same formula as emi_reducing."""
    p = np.asarray(principal, dtype=float)
    r = np.asarray(annual_rate_pct, dtype=float) / 100 / 12
    n = np.asarray(tenure_months, dtype=float)
    growth = (1 + r) ** n
    with np.errstate(divide="ignore", invalid="ignore"):
        emi = p * r * growth / (growth - 1)
    return np.where(r == 0, p / n, emi)


@dataclass(frozen=True)
class InstalmentRow:
    number: int
    opening_balance: float
    interest: float
    principal: float
    emi: float
    closing_balance: float


def amortization_schedule(
    principal: float, annual_rate_pct: float, tenure_months: int) -> list[InstalmentRow]:
    """Month-by-month split of each EMI into interest and principal."""

    emi = emi_reducing(principal, annual_rate_pct, tenure_months)
    r = annual_rate_pct / 100 / 12
    balance = principal
    rows: list[InstalmentRow] = []
    
    for n in range(1, tenure_months + 1):
        interest = balance * r
        if n == tenure_months:  # absorb floating-point residue in the last row
            principal_part = balance
            payment = balance + interest
        else:
            principal_part = emi - interest
            payment = emi
        closing = balance - principal_part
        rows.append(InstalmentRow(n, balance, interest, principal_part, payment, closing))
        balance = closing
    return rows