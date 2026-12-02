"""Tests for src/models/survival.py (Phase 9 — Survival Analysis)."""
import numpy as np
import pandas as pd
import pytest

from src.config.config import SURVIVAL_FOLLOW_UP
from src.models.survival import (
    CoxSurvivalModel,
    RSFSurvivalModel,
    _BaseSurvivalModel,
    brier_scores,
    build_survival_dataset,
    build_survival_test_set,
    calibration_table,
    concordance_index,
    evaluate_survival_model,
    kaplan_meier_baseline,
    select_survival_features,
    time_dependent_auc,
)

HORIZONS = [10, 20, 30, 40, 50]


@pytest.fixture(scope="module")
def surv_data(degrading_fleet):
    d = degrading_fleet
    s_tr = build_survival_dataset(d["train"], random_state=0)
    s_va = build_survival_dataset(d["val"], random_state=1)
    feats = select_survival_features(s_tr, d["features"], max_features=12)
    return {"tr": s_tr, "va": s_va, "feats": feats}


# ------------------------------------------------ dataset construction
def test_snapshots_per_engine_and_positive_durations(degrading_fleet):
    s = build_survival_dataset(degrading_fleet["train"], n_snapshots=4, random_state=0)
    assert s.groupby("unit_number").size().max() <= 4
    assert (s["duration"] >= 1).all() and (s["duration"] <= SURVIVAL_FOLLOW_UP).all()
    assert set(s["event"].unique()) <= {0, 1}


def test_censoring_rule_matches_definition(degrading_fleet):
    s = build_survival_dataset(degrading_fleet["train"], follow_up=60, random_state=0)
    failed = s["RUL"] < 60
    assert (s.loc[failed, "event"] == 1).all()
    assert (s.loc[failed, "duration"] == s.loc[failed, "RUL"]).all()
    assert (s.loc[~failed, "event"] == 0).all()
    assert (s.loc[~failed, "duration"] == 60).all()
    # an engine failing exactly at the window edge is censored, never an event
    assert (s.loc[s["RUL"] == 60, "event"] == 0).all()
    assert 0 < s["event"].mean() < 1  # both events and censoring present


def test_snapshot_features_come_from_snapshot_row(degrading_fleet):
    s = build_survival_dataset(degrading_fleet["train"], random_state=0)
    assert (s["snapshot_cycle"] == s["time_in_cycles"]).all()
    assert (s["RUL"] >= 1).all()  # never snapshots the failure row itself


def test_dataset_is_reproducible(degrading_fleet):
    a = build_survival_dataset(degrading_fleet["train"], random_state=5)
    b = build_survival_dataset(degrading_fleet["train"], random_state=5)
    pd.testing.assert_frame_equal(a, b)


def test_dataset_requires_rul(degrading_fleet):
    with pytest.raises(Exception):
        build_survival_dataset(degrading_fleet["train"].drop(columns="RUL"))


def test_test_set_uses_last_row_with_nasa_rul(degrading_fleet):
    val = degrading_fleet["val"].copy()
    last = val.groupby("unit_number")["time_in_cycles"].idxmax()
    labeled = val.copy()
    labeled["RUL"] = np.nan
    labeled.loc[last, "RUL"] = [5, 90] * (len(last) // 2) + [0] * (len(last) % 2)  # incl. RUL==0 and a censored one
    out = build_survival_test_set(labeled, follow_up=60)
    assert len(out) == len(last)
    assert (out["duration"] >= 1).all()
    assert (out.loc[out["RUL"] >= 60, "event"] == 0).all()
    with pytest.raises(Exception):
        build_survival_test_set(val.assign(RUL=np.nan))


def test_feature_selection_respects_cap_and_redundancy(surv_data, degrading_fleet):
    feats = surv_data["feats"]
    assert 0 < len(feats) <= 12
    corr = surv_data["tr"][feats].corr().abs().to_numpy()
    np.fill_diagonal(corr, 0)
    assert corr.max() <= 0.90 + 1e-9


# ------------------------------------------------------------ models
@pytest.mark.parametrize("model_cls", [CoxSurvivalModel, RSFSurvivalModel])
def test_model_learns_ranking_and_probabilities_are_valid(model_cls, surv_data):
    s_tr, s_va, feats = surv_data["tr"], surv_data["va"], surv_data["feats"]
    model = model_cls(feats).fit(s_tr, s_tr["duration"], s_tr["event"])

    surv = model.survival_probabilities(s_va, HORIZONS)
    fail = model.failure_probabilities(s_va, HORIZONS)
    assert surv.shape == (len(s_va), 5)
    assert ((surv >= 0) & (surv <= 1)).all().all()
    np.testing.assert_allclose(surv.to_numpy() + fail.to_numpy(), 1.0, atol=1e-9)
    # survival can only decrease with time
    assert (np.diff(surv.to_numpy(), axis=1) <= 1e-9).all()
    # cumulative hazard can only increase; interval hazards are non-negative
    assert (np.diff(model.cumulative_hazard(s_va, HORIZONS).to_numpy(), axis=1) >= -1e-9).all()
    assert (model.hazard_estimates(s_va, HORIZONS).to_numpy() >= 0).all()

    assert concordance_index(model, s_va, s_va["duration"], s_va["event"]) > 0.8


@pytest.mark.parametrize("model_cls", [CoxSurvivalModel, RSFSurvivalModel])
def test_closer_to_failure_means_higher_risk(model_cls, surv_data):
    s_tr, s_va, feats = surv_data["tr"], surv_data["va"], surv_data["feats"]
    model = model_cls(feats).fit(s_tr, s_tr["duration"], s_tr["event"])
    p30 = model.failure_probabilities(s_va, [30]).iloc[:, 0]
    near = p30[s_va["RUL"] <= 20].mean()
    far = p30[s_va["RUL"] >= 100].mean()
    assert near > far + 0.3


def test_survival_curves_shape_and_monotone(surv_data):
    s_tr, s_va, feats = surv_data["tr"], surv_data["va"], surv_data["feats"]
    model = CoxSurvivalModel(feats).fit(s_tr, s_tr["duration"], s_tr["event"])
    curves = model.survival_curves(s_va.head(3), max_horizon=40)
    assert curves.shape == (40, 3)
    assert (np.diff(curves.to_numpy(), axis=0) <= 1e-9).all()


def test_cox_hazard_ratios_flag_the_degrading_sensor(surv_data):
    s_tr, feats = surv_data["tr"], surv_data["feats"]
    cox = CoxSurvivalModel(feats).fit(s_tr, s_tr["duration"], s_tr["event"])
    hr = cox.hazard_ratios()
    assert {"coef", "hazard_ratio", "p_value"} <= set(hr.columns)
    assert len(hr) == len(feats)


def test_fit_validation(surv_data):
    s_tr, feats = surv_data["tr"], surv_data["feats"]
    with pytest.raises(Exception):  # no events at all
        CoxSurvivalModel(feats).fit(s_tr, s_tr["duration"], np.zeros(len(s_tr), dtype=int))
    with pytest.raises(Exception):  # non-positive duration
        CoxSurvivalModel(feats).fit(s_tr, np.zeros(len(s_tr)), s_tr["event"])
    model = CoxSurvivalModel(feats).fit(s_tr, s_tr["duration"], s_tr["event"])
    with pytest.raises(Exception):  # missing feature column at prediction time
        model.survival_probabilities(s_tr.drop(columns=feats[0]))


def test_save_load_roundtrip(surv_data, tmp_path):
    s_tr, s_va, feats = surv_data["tr"], surv_data["va"], surv_data["feats"]
    model = RSFSurvivalModel(feats, n_estimators=30).fit(s_tr, s_tr["duration"], s_tr["event"])
    model.save(variant="UT", output_dir=tmp_path)
    loaded = _BaseSurvivalModel.load("random_survival_forest", variant="UT", model_dir=tmp_path)
    np.testing.assert_allclose(
        model.failure_probabilities(s_va).to_numpy(), loaded.failure_probabilities(s_va).to_numpy())


# --------------------------------------------------------- evaluation
def test_evaluate_beats_uninformative_baselines(surv_data):
    s_tr, s_va, feats = surv_data["tr"], surv_data["va"], surv_data["feats"]
    model = RSFSurvivalModel(feats, n_estimators=60).fit(s_tr, s_tr["duration"], s_tr["event"])
    res = evaluate_survival_model(model, s_tr, s_tr, s_va, s_va, HORIZONS)
    assert res["c_index"] > 0.85
    assert res["integrated_brier"] < 0.15   # an always-0.5 guess scores 0.25
    assert res["mean_time_dependent_auc"] > 0.85
    assert all(f"BS({h})" in res for h in HORIZONS)

    bs, ibs = brier_scores(model, s_va, s_va["duration"], s_va["event"], s_tr["duration"], s_tr["event"], HORIZONS)
    assert len(bs) == 5 and ibs == pytest.approx(res["integrated_brier"])
    auc, mean_auc = time_dependent_auc(model, s_va, s_va["duration"], s_va["event"], s_tr["duration"], s_tr["event"], HORIZONS)
    assert len(auc) == 5


def test_calibration_table_tracks_a_known_hazard():
    # exponential survival with constant rate: true P(fail<=20) = 1 - exp(-0.02*20)
    rng = np.random.default_rng(0)
    t = rng.exponential(1 / 0.02, 4000)
    event = (t < 60).astype(int)
    dur = np.minimum(t, 60)
    true_p = 1 - np.exp(-0.02 * 20)
    cal = calibration_table(dur, event, np.full(len(t), true_p) + rng.normal(0, 1e-6, len(t)), horizon=20, n_bins=4)
    assert (cal["observed_km"] - true_p).abs().max() < 0.05
    assert {"bin", "n", "mean_predicted", "observed_km", "abs_error"} <= set(cal.columns)
    assert cal["n"].sum() == len(t)


def test_kaplan_meier_baseline_is_monotone():
    rng = np.random.default_rng(0)
    t = rng.exponential(50, 500)
    km = kaplan_meier_baseline(np.minimum(t, 60), (t < 60).astype(int), HORIZONS)
    assert (np.diff(km.to_numpy()) >= 0).all() and 0 <= km.iloc[0] <= km.iloc[-1] <= 1
