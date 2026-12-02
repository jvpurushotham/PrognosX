"""Tests for src/models/failure.py (Phase 8 — Failure Risk Modeling)."""
import numpy as np
import pandas as pd
import pytest

from src.config.config import FAILURE_HORIZONS
from src.models.failure import (
    FAILURE_MODEL_NAMES,
    compare_failure_models,
    compute_classification_metrics,
    evaluate_failure_model,
    failure_target_name,
    find_threshold_for_recall,
    get_failure_classifiers,
    load_failure_model,
    make_failure_targets,
    predict_failure_probability,
    probability_to_risk_level,
    save_failure_model,
    train_failure_models,
)


# ---------------------------------------------------------------- targets
def test_targets_are_monotone_across_horizons():
    df = pd.DataFrame({"RUL": [0, 5, 10, 11, 25, 30, 31, 49, 50, 51, 200]})
    out = make_failure_targets(df)
    # failing within 10 cycles implies failing within 20, 30, 50
    for small, large in zip(FAILURE_HORIZONS[:-1], FAILURE_HORIZONS[1:]):
        assert (out[failure_target_name(small)] <= out[failure_target_name(large)]).all()


def test_target_boundary_is_inclusive():
    out = make_failure_targets(pd.DataFrame({"RUL": [30, 31]}), horizons=[30])
    assert out["failure_within_30"].tolist() == [1.0, 0.0]  # README: RUL <= 30 -> HIGH


def test_targets_keep_nan_for_unlabeled_rows():
    out = make_failure_targets(pd.DataFrame({"RUL": [5.0, np.nan]}), horizons=[10])
    assert out["failure_within_10"].iloc[0] == 1.0
    assert np.isnan(out["failure_within_10"].iloc[1])


def test_targets_require_rul_column():
    with pytest.raises(Exception):
        make_failure_targets(pd.DataFrame({"x": [1]}))


# ----------------------------------------------------------------- models
def test_all_four_classifiers_defined():
    assert set(get_failure_classifiers()) == set(FAILURE_MODEL_NAMES) == {
        "logistic_regression", "random_forest", "xgboost", "lightgbm"}


def test_train_rejects_single_class_target():
    X = pd.DataFrame(np.random.rand(20, 3), columns=list("abc"))
    with pytest.raises(Exception):
        train_failure_models(X, pd.Series([0] * 20), model_names=["logistic_regression"])


def test_models_beat_chance_on_degrading_fleet(degrading_fleet):
    d = degrading_fleet
    tr, va, feats = make_failure_targets(d["train"]), make_failure_targets(d["val"]), d["features"]
    fitted = train_failure_models(tr[feats], tr["failure_within_30"])
    for name, model in fitted.items():
        m = evaluate_failure_model(model, va[feats], va["failure_within_30"])
        assert m["roc_auc"] > 0.8, f"{name} ROC-AUC {m['roc_auc']:.2f}"
        assert m["pr_auc"] > m["positive_rate"], f"{name} PR-AUC should beat the positive rate"
        assert m["recall"] > 0.5, f"{name} should catch most failures thanks to class weighting"


# ---------------------------------------------------------------- metrics
def test_metrics_perfect_and_confusion_counts():
    y = np.array([0, 0, 1, 1])
    m = compute_classification_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert (m["precision"], m["recall"], m["f1"]) == (1.0, 1.0, 1.0)
    assert m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 0, 0, 2)


def test_metrics_single_class_gives_nan_auc_not_crash():
    m = compute_classification_metrics(np.zeros(5), np.linspace(0, 1, 5))
    assert np.isnan(m["roc_auc"]) and np.isnan(m["pr_auc"])
    assert m["recall"] == 0.0


def test_threshold_for_recall_reaches_target():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.2).astype(int)
    p = np.clip(y * 0.4 + rng.random(500) * 0.6, 0, 1)
    t = find_threshold_for_recall(y, p, target_recall=0.9)
    assert ((p >= t) & (y == 1)).sum() / y.sum() >= 0.9
    assert find_threshold_for_recall(np.zeros(5), np.linspace(0, 1, 5)) == 0.5


def test_compare_sorts_best_first():
    table = compare_failure_models({"a": {"pr_auc": 0.5}, "b": {"pr_auc": 0.9}})
    assert list(table.index) == ["b", "a"]


def test_risk_levels():
    assert [probability_to_risk_level(p) for p in (0.05, 0.3, 0.59, 0.6, 0.95)] == [
        "LOW", "MEDIUM", "MEDIUM", "HIGH", "HIGH"]


# ------------------------------------------------------------ persistence
def test_save_load_predict_roundtrip(degrading_fleet, tmp_path):
    d = degrading_fleet
    tr = make_failure_targets(d["train"])
    feats = d["features"]
    model = train_failure_models(tr[feats], tr["failure_within_20"], model_names=["logistic_regression"])["logistic_regression"]
    save_failure_model(model, "logistic_regression", 20, feats, variant="UT", output_dir=tmp_path, threshold=0.4)

    payload = load_failure_model("logistic_regression", 20, variant="UT", model_dir=tmp_path)
    assert payload["horizon"] == 20 and payload["threshold"] == 0.4 and payload["feature_columns"] == feats

    X = d["val"][feats].assign(extra_column=1.0)  # extra columns are ignored
    p = predict_failure_probability("logistic_regression", 20, X, variant="UT", model_dir=tmp_path)
    assert p.shape == (len(X),) and ((p >= 0) & (p <= 1)).all()

    with pytest.raises(Exception):
        predict_failure_probability("logistic_regression", 20, X.drop(columns=feats[0]), variant="UT", model_dir=tmp_path)


def test_load_missing_model_raises(tmp_path):
    with pytest.raises(Exception):
        load_failure_model("random_forest", 10, variant="NOPE", model_dir=tmp_path)
