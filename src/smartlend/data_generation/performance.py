"""Repayment behaviour simulation, month-end DPD snapshots and output tables."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

from smartlend.data_generation.calibration import bisect_intercept

MACRO_START = np.datetime64("2020-12", "M")
PERSISTENCE = 1.3
PAYMENT_MODES = ["nach", "upi", "online", "cheque", "cash"]
PAYMENT_MODE_P = [0.55, 0.20, 0.15, 0.07, 0.03]


def make_macro(rng: np.random.Generator, n_months: int = 132) -> np.ndarray:
    """Macro stress index (logit scale): AR(1) noise + shock (mid-2022) + persistent rise (from mid-2024)."""
    t = np.arange(n_months)
    noise = np.zeros(n_months)
    for i in range(1, n_months):
        noise[i] = 0.8 * noise[i - 1] + rng.normal(0, 0.06)
    shock_c = int((np.datetime64("2022-06", "M") - MACRO_START).astype(int))
    drift_c = int((np.datetime64("2024-06", "M") - MACRO_START).astype(int))
    return noise + 0.45 * np.exp(-((t - shock_c) / 4.0) ** 2) + 0.25 / (1 + np.exp(-(t - drift_c) / 3.0))


def _age_effect(instalment_no: int) -> float:
    """Seasoning curve: hazard peaks around instalments 10-18."""
    return 0.6 * np.exp(-(((instalment_no - 14) / 9.0) ** 2)) - 0.3


@dataclass
class Simulation:
    tenure: np.ndarray        # (n,)
    due_num: np.ndarray       # (n, kmax) due date, days since epoch
    pay_num: np.ndarray       # (n, kmax) payment day, -1 = never paid (uncensored)
    writeoff_num: np.ndarray  # (n,) -1 = not written off
    kmax: int


def simulate(book: pd.DataFrame, base_logit: float, macro: np.ndarray, rng: np.random.Generator,
             write_off_days: int, max_k: int | None = None) -> Simulation:
    n = len(book)
    w = book["risk_w"].to_numpy()
    tenure = book["tenure_months"].to_numpy(int)
    kmax = int(tenure.max()) if max_k is None else int(min(max_k, tenure.max()))

    first_due = book["first_emi_date"].to_numpy("datetime64[D]")
    first_month = first_due.astype("datetime64[M]")
    due_off = first_due - first_month.astype("datetime64[D]")
    due_num = np.empty((n, kmax), dtype=np.int32)
    for k in range(kmax):
        due_num[:, k] = ((first_month + k).astype("datetime64[D]") + due_off).astype("int64")

    pay_num = np.full((n, kmax), -1, dtype=np.int32)
    arrears = np.zeros(n, dtype=np.int16)
    first_missed = np.full(n, -1, dtype=np.int32)
    prev_late = np.zeros(n, dtype=bool)
    stopped = np.zeros(n, dtype=bool)
    writeoff = np.full(n, -1, dtype=np.int32)
    macro_idx0 = (first_month - MACRO_START).astype(int)
    rows_all = np.arange(n)

    for k in range(kmax):
        active = ~stopped & (k < tenure)
        m = macro[np.clip(macro_idx0 + k, 0, len(macro) - 1)]
        stress = (arrears > 0) | prev_late
        p_late = expit(base_logit + w + m + _age_effect(k + 1) + PERSISTENCE * stress)
        late = active & (rng.random(n) < p_late)
        due_k = due_num[:, k]

        # on-time payers (may also catch up old arrears)
        ontime = active & ~late
        pay_num[ontime, k] = due_k[ontime]
        p_catch = expit(1.0 - 0.9 * w - 0.5 * arrears)
        catch = ontime & (arrears > 0) & (rng.random(n) < p_catch)
        rows = np.flatnonzero(catch)
        if rows.size:
            sub = pay_num[rows, :k]
            pay_num[rows, :k] = np.where(sub == -1, due_k[rows][:, None], sub)
            arrears[rows] = 0
            first_missed[rows] = -1

        # late payers: pay late (cure) or miss the instalment
        p_cure = expit(1.6 - 0.8 * w - 0.4 * arrears)
        cured = late & (rng.random(n) < p_cure)
        delay = np.clip(np.rint(rng.lognormal(np.log(18), 0.9, n)), 1, 75).astype(np.int32)
        pay_num[cured, k] = due_k[cured] + delay[cured]
        missed = late & ~cured
        first_missed[missed & (first_missed == -1)] = k
        arrears[missed] += 1

        # write-off when the oldest unpaid instalment is too old
        has = (arrears > 0) & ~stopped
        if has.any():
            fm_due = due_num[rows_all, np.maximum(first_missed, 0)]
            over = has & ((due_k - fm_due) >= write_off_days)
            stopped |= over
            writeoff[over] = fm_due[over] + write_off_days
        prev_late = late

    # loans that finished their tenure still in arrears are written off (no further cure modelled)
    left = (arrears > 0) & ~stopped & (tenure <= kmax)
    fm_due = due_num[rows_all, np.maximum(first_missed, 0)]
    writeoff[left] = fm_due[left] + write_off_days
    pay_num[(writeoff[:, None] >= 0) & (pay_num > writeoff[:, None])] = -1   # no payments after write-off
    return Simulation(tenure, due_num, pay_num, writeoff, kmax)


def principal_due_matrix(principal, rate_pct, emi, tenure, kmax) -> np.ndarray:
    """Principal component of each instalment (closed-form reducing-balance schedule)."""
    r = (rate_pct / 100 / 12)[:, None]
    k = np.arange(kmax + 1)[None, :]
    bal = principal[:, None] * (1 + r) ** k - emi[:, None] * ((1 + r) ** k - 1) / r
    pdue = bal[:, :-1] - bal[:, 1:]
    pdue = np.where(np.arange(kmax)[None, :] < tenure[:, None], pdue, 0.0)
    return np.maximum(pdue, 0.0)


def snapshot_history(sim: Simulation, book: pd.DataFrame, cutoff: str,
                     window_days: int | None = None, with_principal: bool = True) -> pd.DataFrame:
    """Month-end DPD / outstanding / status per loan. Uses only payments dated <= snapshot date."""
    n = len(book)
    disb = book["disbursement_date"].to_numpy("datetime64[D]").astype("int64")
    exists = np.arange(sim.kmax)[None, :] < sim.tenure[:, None]
    if with_principal:
        principal = book["principal"].to_numpy()
        pdue = principal_due_matrix(principal, book["rate"].to_numpy(), book["emi"].to_numpy(),
                                    sim.tenure, sim.kmax)
    big = np.iinfo(np.int32).max
    ended = np.zeros(n, dtype=bool)
    frames = []
    for me in pd.date_range(book["disbursement_date"].min(), cutoff, freq="ME"):
        asof = int(me.to_datetime64().astype("datetime64[D]").astype("int64"))
        live = (disb <= asof) & ~ended
        if window_days is not None:
            live &= (asof - disb) <= window_days
        idx = np.flatnonzero(live)
        if idx.size == 0:
            continue
        due, pay, ex = sim.due_num[idx], sim.pay_num[idx], exists[idx]
        paid_by = (pay >= 0) & (pay <= asof)
        overdue = ex & (due < asof) & ~paid_by
        oldest = np.where(overdue, due, big).min(axis=1)
        dpd = np.where(overdue.any(axis=1), asof - oldest, 0)
        all_paid = (paid_by | ~ex).all(axis=1)
        wo = (sim.writeoff_num[idx] >= 0) & (sim.writeoff_num[idx] <= asof)
        status = np.where(all_paid, "closed", np.where(wo, "written_off", "active"))
        out = np.zeros(idx.size)
        if with_principal:
            out = np.maximum(principal[idx] - (pdue[idx] * paid_by).sum(axis=1), 0).round(2)
            out = np.where(all_paid, 0.0, out)
        frames.append(pd.DataFrame({"i": idx, "as_of_date": me, "dpd": dpd,
                                    "outstanding_principal": out, "loan_status": status}))
        ended[idx[status != "active"]] = True
    return pd.concat(frames, ignore_index=True)


def default_flag_12m(hist: pd.DataFrame, disb_num: np.ndarray, n: int, threshold: int,
                     window_days: int) -> np.ndarray:
    """True if DPD > threshold at any month-end within window_days of disbursement."""
    i = hist["i"].to_numpy()
    asof = hist["as_of_date"].to_numpy("datetime64[D]").astype("int64")
    bad = i[((asof - disb_num[i]) <= window_days) & (hist["dpd"].to_numpy() > threshold)]
    flag = np.zeros(n, dtype=bool)
    flag[bad] = True
    return flag


def calibrate_base_logit(book, macro, cfg, threshold, window_days, seed) -> float:
    """Pick the intercept so the 12m default rate (approved, full window) hits the target."""
    n = len(book)
    disb_num = book["disbursement_date"].to_numpy("datetime64[D]").astype("int64")
    cutoff_num = np.datetime64(cfg["observation_cutoff"], "D").astype("int64")
    mask = book["approved"].to_numpy() & (disb_num + window_days <= cutoff_num)

    def rate(b: float) -> float:
        sim = simulate(book, b, macro, np.random.default_rng(seed), cfg["write_off_after_days"], max_k=13)
        hist = snapshot_history(sim, book, cfg["observation_cutoff"], window_days, with_principal=False)
        return float(default_flag_12m(hist, disb_num, n, threshold, window_days)[mask].mean())

    return bisect_intercept(rate, cfg["target_default_rate_12m"], lo=-9.0, hi=3.0, iters=14)


def build_tables(book, sim, hist, cutoff, rng) -> dict:
    """Approved loans -> loans, repayment_schedules, repayments, loan_status_history."""
    cutoff_num = int(np.datetime64(cutoff, "D").astype("int64"))
    approved = book["approved"].to_numpy()
    idx = np.flatnonzero(approved)
    loan_id_of = np.zeros(len(book), dtype=np.int64)
    loan_id_of[idx] = np.arange(1, idx.size + 1)
    loan_ids = loan_id_of[idx]

    tenure, kmax = sim.tenure[idx], sim.kmax
    ex = np.arange(kmax)[None, :] < tenure[:, None]
    emi = book["emi"].to_numpy()[idx]
    pdue = np.round(principal_due_matrix(book["principal"].to_numpy()[idx], book["rate"].to_numpy()[idx],
                                         emi, tenure, kmax), 2)
    idue = np.maximum(np.round(emi[:, None] - pdue, 2), 0)

    li, kk = np.nonzero(ex)
    pay = sim.pay_num[idx][li, kk]
    schedule = pd.DataFrame({
        "schedule_id": np.arange(1, li.size + 1), "loan_id": loan_ids[li],
        "instalment_no": (kk + 1).astype(np.int16),
        "due_date": sim.due_num[idx][li, kk].astype("int64").astype("datetime64[D]"),
        "emi_due": emi[li], "principal_due": pdue[li, kk], "interest_due": idue[li, kk],
    })
    paid = (pay >= 0) & (pay <= cutoff_num)
    repayments = pd.DataFrame({
        "payment_id": np.arange(1, int(paid.sum()) + 1),
        "loan_id": loan_ids[li][paid], "schedule_id": schedule["schedule_id"].to_numpy()[paid],
        "payment_date": pay[paid].astype("int64").astype("datetime64[D]"),
        "amount_paid": emi[li][paid],
        "payment_mode": rng.choice(PAYMENT_MODES, size=int(paid.sum()), p=PAYMENT_MODE_P),
    })

    pay_m = sim.pay_num[idx]
    paid_m = (pay_m >= 0) & (pay_m <= cutoff_num)
    closed = (paid_m | ~ex).all(axis=1)
    wo = sim.writeoff_num[idx]
    written_off = ~closed & (wo >= 0) & (wo <= cutoff_num)
    status = np.where(closed, "closed", np.where(written_off, "written_off", "active"))
    last_pay = np.where(ex, pay_m, -1).max(axis=1)
    closure_num = np.where(closed, last_pay, np.where(written_off, wo, -1))
    closure_date = pd.Series(closure_num.astype("int64").astype("datetime64[D]")).where(closure_num >= 0)
    loans = pd.DataFrame({
        "loan_id": loan_ids, "application_id": book["application_id"].to_numpy()[idx],
        "disbursement_date": book["disbursement_date"].to_numpy()[idx],
        "principal_amount": book["principal"].to_numpy()[idx],
        "interest_rate_pct": book["rate"].to_numpy()[idx], "tenure_months": tenure,
        "emi_amount": emi, "first_emi_date": book["first_emi_date"].to_numpy()[idx],
        "loan_status": status, "closure_date": closure_date,
    })

    h = hist[approved[hist["i"].to_numpy()]].sort_values(["i", "as_of_date"], kind="stable")
    dpd = h["dpd"].to_numpy()
    bucket = np.select([dpd == 0, dpd <= 30, dpd <= 60, dpd <= 90], ["0", "1-30", "31-60", "61-90"], "90+")
    history = pd.DataFrame({
        "history_id": np.arange(1, len(h) + 1), "loan_id": loan_id_of[h["i"].to_numpy()],
        "as_of_date": h["as_of_date"].to_numpy(), "dpd": dpd, "dpd_bucket": bucket,
        "outstanding_principal": h["outstanding_principal"].to_numpy(),
        "loan_status": h["loan_status"].to_numpy(),
    })
    return dict(loans=loans, repayment_schedules=schedule, repayments=repayments,
                loan_status_history=history)