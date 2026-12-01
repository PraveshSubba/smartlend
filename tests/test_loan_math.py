import pytest
import numpy as np

from smartlend.finance.loan_math import (
    amortization_schedule, emi_flat, emi_reducing, emi_to_income, ltv,
)
from smartlend.finance.loan_math import emi_reducing_vec


def test_vectorised_matches_scalar():
    p = np.array([800_000.0, 300_000.0])
    r = np.array([12.0, 18.5])
    n = np.array([36, 24])
    out = emi_reducing_vec(p, r, n)
    for i in range(2):
        assert out[i] == pytest.approx(emi_reducing(p[i], r[i], int(n[i])))

def test_emi_reducing_known_value():
    assert emi_reducing(800_000, 12, 36) == pytest.approx(26_571.45, abs=0.01)

def test_emi_zero_rate_is_simple_division():
    assert emi_reducing(120_000, 0, 12) == pytest.approx(10_000)


def test_emi_flat_known_value():
    assert emi_flat(800_000, 12, 36) == pytest.approx(30_222.22, abs=0.01)


def test_ltv_and_emi_to_income():
    assert ltv(800_000, 1_000_000) == pytest.approx(0.80)
    assert emi_to_income(26_571.48, 60_000) == pytest.approx(0.4429, abs=0.001)


def test_schedule_first_row_and_closure():
    rows = amortization_schedule(800_000, 12, 36)
    assert rows[0].interest == pytest.approx(8_000)
    assert rows[0].principal == pytest.approx(18_571.45, abs=0.01)
    assert rows[-1].closing_balance == pytest.approx(0, abs=1e-6)
    assert sum(r.principal for r in rows) == pytest.approx(800_000)


@pytest.mark.parametrize("args", [(0, 12, 36), (1000, -1, 36), (1000, 12, 0)])
def test_invalid_inputs_raise(args):
    with pytest.raises(ValueError):
        emi_reducing(*args)