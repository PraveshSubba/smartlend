import numpy as np
import pandas as pd
import pytest

from smartlend.explainability.shap_utils import (
    explain_one, format_value, group_shap, linear_shap, original_feature,
)
from smartlend.models.credit_risk import make_logreg


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n),
                       "x3": np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n)),
                       "c": rng.choice(["a", "b", "c"], n)})
    logit = -2 + 1.2 * df["x1"] - 0.8 * df["x2"] + (df["c"] == "a") * 0.7
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df, y


def _fit():
    df, y = _toy()
    return df, make_logreg(["x1", "x2", "x3"], ["c"]).fit(df, y)


def test_linear_shap_is_additive():
    df, model = _fit()
    res = linear_shap(model, df, df.iloc[:50])
    total = res.base_value + res.values.sum(axis=1)
    assert np.allclose(total, model.decision_function(df.iloc[:50]), atol=1e-6)


def test_linear_shap_uses_full_background_mean():
    df, model = _fit()
    res = linear_shap(model, df, df.iloc[:20])
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    xb, xt = prep.transform(df).to_numpy(), prep.transform(df.iloc[:20]).to_numpy()
    expected = (xt - xb.mean(axis=0)) * clf.coef_[0]
    assert np.allclose(res.values, expected, atol=1e-9)


def test_base_value_is_mean_log_odds_of_background():
    df, model = _fit()
    res = linear_shap(model, df, df.iloc[:20])
    assert res.base_value == pytest.approx(model.decision_function(df).mean(), abs=1e-9)

def test_grouping_preserves_row_sums_and_names():
    df, model = _fit()
    res = linear_shap(model, df, df.iloc[:30])
    g = group_shap(res.values, res.columns, ["c"])
    assert set(g.columns) == {"x1", "x2", "x3", "c"}
    assert np.allclose(g.sum(axis=1), res.values.sum(axis=1))


def test_original_feature_mapping():
    cats = ["employment_type", "vehicle_category"]
    assert original_feature("missingindicator_bureau_score", cats) == "bureau_score"
    assert original_feature("employment_type_salaried", cats) == "employment_type"
    assert original_feature("vehicle_age", cats) == "vehicle_age"
    assert original_feature("vehicle_category_tractor", cats) == "vehicle_category"


def test_explain_one_orders_and_splits_by_sign():
    shap_row = pd.Series({"a": 0.5, "b": -0.2, "c": 0.1, "d": -0.7})
    raw = pd.Series({"a": 600.0, "b": 0.3, "c": np.nan, "d": "salaried"})
    spec = {"a": {"label": "A", "fmt": "int"}, "b": {"label": "B", "fmt": "pct"},
            "c": {"label": "C", "fmt": "int"}, "d": {"label": "D", "fmt": "cat"}}
    out = explain_one(shap_row, raw, base_value=-2.0, spec=spec, top_k=2)
    assert [i["feature"] for i in out["increases_risk"]] == ["a", "c"]
    assert [i["feature"] for i in out["reduces_risk"]] == ["d", "b"]
    assert out["increases_risk"][1]["display_value"] == "not available"
    assert out["probability"] == pytest.approx(1 / (1 + np.exp(-(-2.0 + shap_row.sum()))))


def test_format_value():
    assert format_value(0.456, "pct") == "46%"
    assert format_value(np.log(50000), "log_inr") == "Rs 50,000"
    assert format_value(1, "flag") == "Yes"

def test_cached_explainer_matches_linear_shap():
    from smartlend.explainability.shap_utils import LinearShapExplainer
    df, model = _fit()
    a = linear_shap(model, df, df.iloc[:15])
    b = LinearShapExplainer(model, df).explain(df.iloc[:15])
    assert np.allclose(a.values, b.values) and a.base_value == pytest.approx(b.base_value)