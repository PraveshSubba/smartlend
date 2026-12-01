"""Generate the SIMULATED SmartLend dataset into data/synthetic/.

Usage (project root):  python scripts/generate_data.py
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import yaml

from smartlend.config import PROJECT_ROOT
from smartlend.data_generation.performance import (
    build_tables, calibrate_base_logit, default_flag_12m, make_macro, simulate, snapshot_history,
)
from smartlend.data_generation.population import build_population

log = logging.getLogger("generate_data")
OUT = PROJECT_ROOT / "data" / "synthetic"


def _yaml(name: str) -> dict:
    return yaml.safe_load((PROJECT_ROOT / "configs" / name).read_text(encoding="utf-8"))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    cfg, defs = _yaml("simulation.yaml"), _yaml("definitions.yaml")
    thr = defs["credit_risk"]["default_dpd_threshold"]
    window_days = round(defs["credit_risk"]["label_window_months"] * 30.4375)
    seed = cfg["seed"]

    pop = build_population(cfg, np.random.default_rng(seed))
    book = pop["book"]
    log.info("population built: %d applications, %.1f%% approved", len(book), 100 * book["approved"].mean())

    macro = make_macro(np.random.default_rng(seed + 1))
    base_logit = calibrate_base_logit(book, macro, cfg, thr, window_days, seed + 2)
    log.info("calibrated base_logit = %.3f", base_logit)

    sim = simulate(book, base_logit, macro, np.random.default_rng(seed + 2), cfg["write_off_after_days"])
    hist = snapshot_history(sim, book, cfg["observation_cutoff"])
    tables = build_tables(book, sim, hist, cfg["observation_cutoff"], np.random.default_rng(seed + 3))

    # ---- simulation ground truth (NOT loaded to the database)
    n = len(book)
    disb_num = book["disbursement_date"].to_numpy("datetime64[D]").astype("int64")
    cutoff_num = np.datetime64(cfg["observation_cutoff"], "D").astype("int64")
    truth = pop["truth"].copy()
    truth["default_12m"] = default_flag_12m(hist, disb_num, n, thr, window_days)
    truth["full_window"] = disb_num + window_days <= cutoff_num

    OUT.mkdir(parents=True, exist_ok=True)
    all_tables = {k: pop[k] for k in ("branches", "customers", "vehicles", "loan_applications",
                                       "credit_assessments")} | tables
    for name, df in all_tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False, date_format="%Y-%m-%d")
        log.info("wrote %-22s %9d rows", name, len(df))
    truth.to_csv(OUT / "_simulation_truth.csv", index=False)

    # ---- summary
    ap, fw = truth["approved"], truth["full_window"]
    log.info("12m default rate, approved & full window : %.2f%%", 100 * truth.loc[ap & fw, "default_12m"].mean())
    log.info("12m default rate, REJECTED (counterfactual): %.2f%%", 100 * truth.loc[~ap & fw, "default_12m"].mean())
    by_cat = (truth.assign(cat=book["vehicle_category"]).loc[ap & fw]
              .groupby("cat")["default_12m"].agg(["mean", "size"]).round(4))
    log.info("default rate by vehicle category:\n%s", by_cat)
    log.info("loan status mix:\n%s", tables["loans"]["loan_status"].value_counts())
    log.info("done in %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()