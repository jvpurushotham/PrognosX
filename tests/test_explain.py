"""Tests for src/models/explain.py (Phase 10 — Explainability).

Ground truth comes from the `degrading_fleet` fixture: only sensor_4 really
degrades, so every importance method should rank it first.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.models.baseline import get_baseline_models
from src.models.explain import (
    aggregate_by_kind,
    aggregate_by_signal,
    base_signal,
    compute_shap_values,
    describe_feature,
    explain_instance,
    feature_kind,
    global_shap_importance,
    model_feature_importance,
    partial_dependence_table,
    permutation_importance_table,
    sensor_monotonicity,
    sensor_ranking_table,
    summarize_top_signals,
    survival_permutation_importance,
)
from src.models.failure import make_failure_targets, train_failure_models
from src.models.survival import CoxSurvivalModel, build_survival_dataset, select_survival_features

TRUE_SENSOR = "sensor_4"


@pytest.fixture(scope="module")
def fitted(degrading_fleet):
    d = degrading_fleet
    feats = d["features"]
    tr, va = make_failure_targets(d["train"]), make_failure_targets(d["val"])
    reg = get_baseline_models()["xgboost"].set_params(n_estimators=80).fit(tr[feats], tr["RUL_clipped"])
    clfs = train_failure_models(tr[feats], tr["failure_within_30"])
    return {"reg": reg, "clfs": clfs, "tr": tr, "va": va, "feats": feats}


# ------------------------------------------------------- name parsing
@pytest.mark.parametrize("name,signal,kind", [
    ("sensor_11", "sensor_11", "current_reading"),
    ("sensor_11_roll_std_5", "sensor_11", "variance"),
    ("sensor_2_roll_mean_20", "sensor_2", "average_level"),
    ("sensor_4_roll_max_10", "sensor_4", "recent_extreme"),
    ("sensor_7_lag_5", "sensor_7", "past_value"),
    ("sensor_3_slope_10", "sensor_3", "trend"),
    ("sensor_3_roc", "sensor_3", "rate_of_change"),
    ("sensor_3_pct_change", "sensor_3", "pct_change"),
    ("sensor_9_cumsum_change", "sensor_9", "cumulative_drift"),
    ("sensor_9_ema_10", "sensor_9", "smoothed_level"),
    ("sensor_12_health_index", "sensor_12", "health_index"),
    ("setting_1", "setting_1", "current_reading"),
])
def test_name_parsing(name, signal, kind):
    assert base_signal(name) == signal and feature_kind(name) == kind
    assert isinstance(describe_feature(name), str) and describe_feature(name)


# ------------------------------------------------ built-in importance
def test_native_importance_normalised_and_finds_signal(fitted):
    imp = model_feature_importance(fitted["reg"], fitted["feats"])
    assert imp.sum() == pytest.approx(1.0)
    assert aggregate_by_signal(imp).index[0] == TRUE_SENSOR


def test_native_importance_handles_pipeline_and_rejects_unsupported(fitted):
    imp = model_feature_importance(fitted["clfs"]["logistic_regression"], fitted["feats"])
    assert (imp >= 0).all() and aggregate_by_signal(imp).index[0] == TRUE_SENSOR
    with pytest.raises(Exception):
        model_feature_importance(object(), fitted["feats"])
    with pytest.raises(Exception):  # length mismatch
        model_feature_importance(fitted["reg"], fitted["feats"][:-1])


# --------------------------------------------------- permutation
def test_permutation_importance_regressor(fitted):
    pi = permutation_importance_table(
        fitted["reg"], fitted["va"][fitted["feats"]], fitted["va"]["RUL_clipped"], n_repeats=2, max_samples=600)
    assert {"importance_mean", "importance_std"} <= set(pi.columns)
    assert aggregate_by_signal(pi["importance_mean"].clip(lower=0)).index[0] == TRUE_SENSOR


def test_permutation_importance_classifier_uses_pr_auc(fitted):
    pi = permutation_importance_table(
        fitted["clfs"]["random_forest"], fitted["va"][fitted["feats"]], fitted["va"]["failure_within_30"],
        scoring="average_precision", n_repeats=2, max_samples=600)
    assert aggregate_by_signal(pi["importance_mean"].clip(lower=0)).index[0] == TRUE_SENSOR


def test_permutation_importance_is_reproducible(fitted):
    args = (fitted["reg"], fitted["va"][fitted["feats"]], fitted["va"]["RUL_clipped"])
    a = permutation_importance_table(*args, n_repeats=2, max_samples=300, random_state=3)
    b = permutation_importance_table(*args, n_repeats=2, max_samples=300, random_state=3)
    pd.testing.assert_frame_equal(a, b)


# ------------------------------------------------------------ SHAP
@pytest.mark.parametrize("name", ["logistic_regression", "random_forest", "xgboost", "lightgbm"])
def test_shap_for_every_classifier_type(name, fitted):
    feats, va = fitted["feats"], fitted["va"]
    sv, X_used, expected = compute_shap_values(
        fitted["clfs"][name], va[feats], X_background=fitted["tr"][feats], max_explain=120)
    assert sv.shape == (len(X_used), len(feats)) and len(X_used) == 120
    assert np.isfinite(sv).all() and np.isfinite(expected)
    assert aggregate_by_signal(global_shap_importance(sv, feats)).index[0] == TRUE_SENSOR


def test_shap_regressor_is_additive(fitted):
    """SHAP's defining property: base value + sum of contributions = the model's prediction."""
    feats, va = fitted["feats"], fitted["va"]
    sv, X_used, expected = compute_shap_values(fitted["reg"], va[feats], max_explain=80)
    np.testing.assert_allclose(expected + sv.sum(axis=1), fitted["reg"].predict(X_used), atol=1e-2)


def test_shap_subsampling_is_reproducible_and_bounded(fitted):
    feats, va = fitted["feats"], fitted["va"]
    _, a, _ = compute_shap_values(fitted["reg"], va[feats], max_explain=50, random_state=1)
    _, b, _ = compute_shap_values(fitted["reg"], va[feats], max_explain=50, random_state=1)
    assert len(a) == 50 and a.index.equals(b.index)


def test_shap_binary_rf_returns_positive_class_2d(fitted):
    feats, va = fitted["feats"], fitted["va"]
    rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(fitted["tr"][feats], fitted["tr"]["failure_within_30"])
    sv, X_used, expected = compute_shap_values(rf, va[feats], max_explain=40)
    assert sv.ndim == 2 and 0 <= expected <= 1


# ----------------------------------------------------- aggregation
def test_aggregate_by_signal_sums_siblings():
    imp = pd.Series({"sensor_1_roll_mean_5": 0.2, "sensor_1_lag_1": 0.3, "sensor_2": 0.5})
    agg = aggregate_by_signal(imp)
    assert agg["sensor_1"] == pytest.approx(0.5) and agg["sensor_2"] == pytest.approx(0.5)
    assert aggregate_by_signal(imp, normalize=False).sum() == pytest.approx(1.0)


def test_aggregate_by_kind():
    imp = pd.Series({"sensor_1_roll_std_5": 0.6, "sensor_2_roll_std_10": 0.2, "sensor_3_slope_10": 0.2})
    k = aggregate_by_kind(imp)
    assert k.index[0] == "variance" and k["variance"] == pytest.approx(0.8)


def test_sensor_ranking_table_consensus(fitted):
    feats = fitted["feats"]
    table = sensor_ranking_table({
        "native": model_feature_importance(fitted["reg"], feats),
        "native_clf": model_feature_importance(fitted["clfs"]["random_forest"], feats)})
    assert table.index[0] == TRUE_SENSOR and table.loc[TRUE_SENSOR, "mean_rank"] == 1.0
    assert {"native_share", "native_clf_share", "mean_share", "mean_rank"} <= set(table.columns)


def test_sensor_monotonicity_finds_drifting_sensor(degrading_fleet):
    mono = sensor_monotonicity(degrading_fleet["train"], ["sensor_1", "sensor_4"])
    assert mono.index[0] == TRUE_SENSOR and mono[TRUE_SENSOR] > 0.9 and mono["sensor_1"] < 0.4


# ------------------------------------------------ per-engine explanation
def test_explain_instance_orders_by_magnitude_and_labels_effect():
    values = pd.Series([1.0, 2.0, 3.0], index=["sensor_1_roll_std_5", "sensor_2_slope_10", "sensor_3_health_index"])
    shap_row = np.array([0.1, -0.9, 0.5])
    risk = explain_instance(shap_row, values, top_n=2, output_means="risk")
    assert risk["feature"].tolist() == ["sensor_2_slope_10", "sensor_3_health_index"]
    assert risk["effect"].tolist() == ["lowers failure risk", "raises failure risk"]
    # for an RUL regressor the sign is inverted: positive SHAP = longer life = LOWER risk
    rul = explain_instance(shap_row, values, top_n=2, output_means="rul")
    assert rul["effect"].tolist() == ["raises failure risk", "lowers failure risk"]
    with pytest.raises(ValueError):
        explain_instance(shap_row, values, output_means="bogus")


def test_summarize_top_signals_one_line_per_sensor():
    contrib = pd.DataFrame({
        "signal": ["Sensor 11", "Sensor 11", "Sensor 4", "Sensor 7"],
        "description": ["degradation away from healthy baseline", "high recent variance", "strong recent trend", "x"],
        "effect": ["raises failure risk"] * 4})
    lines = summarize_top_signals(contrib, n=3)
    assert len(lines) == 3 and lines[0].startswith("Sensor 11 — degradation") and lines[1].startswith("Sensor 4")


def test_explanation_of_a_failing_engine_blames_the_true_sensor(fitted):
    feats, va = fitted["feats"], fitted["va"]
    model = fitted["clfs"]["xgboost"]
    near_failure = va[va["RUL"] <= 5].head(40)
    sv, X_used, _ = compute_shap_values(model, near_failure[feats], max_explain=40)
    contrib = explain_instance(sv[0], X_used.iloc[0], top_n=5, output_means="risk")
    assert contrib.iloc[0]["signal"] == "Sensor 4" and contrib.iloc[0]["effect"] == "raises failure risk"


# -------------------------------------------------- partial dependence
def test_partial_dependence_is_monotone_for_the_degrading_feature(fitted):
    feats, va = fitted["feats"], fitted["va"]
    pd_table = partial_dependence_table(fitted["reg"], va[feats], "sensor_4_health_index", grid_resolution=8)
    assert list(pd_table.columns) == ["sensor_4_health_index", "average_prediction"]
    # more degradation -> lower predicted RUL
    assert pd_table["average_prediction"].iloc[0] > pd_table["average_prediction"].iloc[-1]


# --------------------------------------------------------- survival
def test_survival_permutation_importance_and_hazard_ratios(degrading_fleet):
    d = degrading_fleet
    s_tr, s_va = build_survival_dataset(d["train"], random_state=0), build_survival_dataset(d["val"], random_state=1)
    feats = select_survival_features(s_tr, d["features"], max_features=12)
    cox = CoxSurvivalModel(feats).fit(s_tr, s_tr["duration"], s_tr["event"])
    pi = survival_permutation_importance(cox, s_va, s_va["duration"], s_va["event"], n_repeats=2)
    assert set(pi.index) == set(feats) and pi.attrs["baseline_c_index"] > 0.8
    assert pi["importance_mean"].iloc[0] > 0.01  # shuffling the best feature must hurt the ranking
    assert aggregate_by_signal(pi["importance_mean"].clip(lower=0)).index[0] == TRUE_SENSOR
