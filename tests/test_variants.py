"""Phases 15-17 — operating-condition normalisation, fault modes, multi-variant pipeline, drift utilities."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from src.config.config import COLUMN_NAMES, SENSOR_COLUMNS, SETTING_COLUMNS
from src.data.transformation import OperatingConditionNormalizer
from src.entity.config_entity import TrainingPipelineConfig
from src.features.fault_modes import analyze_fault_modes, engine_degradation_signatures, silhouette_verdict
from src.pipelines import load_pipeline_module
from src.utils.drift import ks_drift_table, out_of_range_sensors, population_stability_index
from tests.synthetic import make_fleet, write_synthetic_cmapss

training = load_pipeline_module("training-pipeline")
inference = load_pipeline_module("inference-pipeline")


def frame(n_engines=20, seed=1, **kw):
    arr, _, modes = make_fleet(n_engines, np.random.default_rng(seed), **kw)
    return pd.DataFrame(arr, columns=COLUMN_NAMES).astype({"unit_number": int, "time_in_cycles": int}), modes


# ---------------- OperatingConditionNormalizer ----------------
def test_normalizer_recovers_six_conditions_and_removes_offsets():
    df, _ = frame(n_conditions=6)
    norm = OperatingConditionNormalizer(6).fit(df, SENSOR_COLUMNS, SETTING_COLUMNS)
    out = norm.transform(df)
    assert out["operating_condition"].nunique() == 6
    # a non-degrading sensor should now have ~zero mean inside every regime
    per_cond_means = out.groupby("operating_condition")["sensor_1"].mean().abs()
    assert (per_cond_means < 0.05).all()
    # ...and its overall spread collapses from the regime offsets to ~1
    assert out["sensor_1"].std() < 1.5 < df["sensor_1"].std()


def test_normalizer_roundtrip_dict_gives_identical_output():
    df, _ = frame(n_conditions=6)
    a = OperatingConditionNormalizer(6).fit(df, SENSOR_COLUMNS, SETTING_COLUMNS)
    b = OperatingConditionNormalizer.from_dict(a.to_dict())
    pd.testing.assert_frame_equal(a.transform(df), b.transform(df))


def test_normalizer_json_serialisable_and_assigns_unseen_rows():
    import json
    df, _ = frame(n_conditions=6)
    norm = OperatingConditionNormalizer(6).fit(df, SENSOR_COLUMNS, SETTING_COLUMNS)
    json.dumps(norm.to_dict())
    odd = df.head(3).copy()
    odd[SETTING_COLUMNS] += 5.0  # unseen operating point -> nearest regime, not an error
    assert len(norm.assign(odd)) == 3


def test_normalizer_unfitted_raises():
    with pytest.raises(Exception):
        OperatingConditionNormalizer().assign(pd.DataFrame({c: [0.0] for c in SETTING_COLUMNS}))


def test_single_condition_data_does_not_break_normalizer():
    df, _ = frame(n_conditions=1)
    out = OperatingConditionNormalizer(6).fit_transform(df, SENSOR_COLUMNS, SETTING_COLUMNS)
    assert np.isfinite(out[SENSOR_COLUMNS].to_numpy()).all()


# ---------------- fault modes ----------------
def test_fault_modes_recovers_two_planted_modes():
    df, modes = frame(n_engines=40, seed=3, fault_modes=2)
    res = analyze_fault_modes(df, n_modes=2)
    truth = pd.Series(modes, index=range(1, 41)).reindex(res["labels"].index)
    assert adjusted_rand_score(truth, res["labels"]) > 0.8
    assert res["silhouette"] > 0.25 and set(res["descriptions"]) == {0, 1}


def test_fault_modes_single_mode_data_scores_poorly():
    df, _ = frame(n_engines=40, seed=3, fault_modes=1)
    res = analyze_fault_modes(df, n_modes=2)
    assert res["silhouette"] < 0.5  # no planted structure -> no clear separation claimed


def test_fault_modes_with_multi_condition_data_needs_normalisation():
    df, modes = frame(n_engines=40, seed=5, n_conditions=6, fault_modes=2)
    norm = OperatingConditionNormalizer(6).fit(df, SENSOR_COLUMNS, SETTING_COLUMNS)
    good = analyze_fault_modes(df, normalizer=norm)
    truth = pd.Series(modes, index=range(1, 41)).reindex(good["labels"].index)
    assert adjusted_rand_score(truth, good["labels"]) > 0.6


def test_signatures_shape_and_verdicts():
    df, _ = frame(n_engines=10)
    sig = engine_degradation_signatures(df)
    assert len(sig) == 10 and sig.shape[1] >= 3
    assert silhouette_verdict(0.7).startswith("clear") and silhouette_verdict(0.1).startswith("no")


def test_too_few_engines_raises():
    df, _ = frame(n_engines=3)
    with pytest.raises(Exception):
        analyze_fault_modes(df)


# ---------------- multi-condition pipeline (FD002-style) ----------------
@pytest.fixture(scope="module")
def fd002(tmp_path_factory):
    root = tmp_path_factory.mktemp("fd002")
    write_synthetic_cmapss(root / "raw", "FD002", n_train=36, n_test=10, n_conditions=6)
    cfg = TrainingPipelineConfig(
        "FD002", raw_dir=root / "raw", processed_dir=root / "proc", models_dir=root / "models",
        reports_dir=root / "rep", rul_models=["xgboost"], failure_models=["xgboost"],
        failure_horizons=[30], run_survival=False)
    summary = training.TrainingPipeline(cfg).run()
    return root, cfg, summary


def test_fd002_pipeline_uses_normalisation_and_stores_it(fd002):
    import json
    root, cfg, summary = fd002
    assert summary["data"]["condition_normalization"] is True
    spec = json.loads(cfg.feature_spec_path.read_text())
    assert spec["normalizer"]["n_conditions"] == 6


def test_fd002_inference_applies_the_same_normalisation(fd002):
    root, cfg, _ = fd002
    pipe = inference.InferencePipeline.load("FD002", root / "models")
    assert pipe.normalizer is not None and pipe.model_info["condition_normalization"] is True
    df = pd.read_csv(root / "raw" / "test_FD002.txt", sep=r"\s+", header=None, names=COLUMN_NAMES)
    res = pipe.predict(df[df.unit_number == 1].drop(columns="unit_number"))
    assert res["variant"] == "FD002" and res["rul"]["predicted_cycles"] >= 0


def test_normalisation_improves_multi_condition_rul(tmp_path):
    write_synthetic_cmapss(tmp_path / "raw", "FD002", n_train=36, n_test=12, n_conditions=6)
    rmse = {}
    for flag in (True, False):
        cfg = TrainingPipelineConfig(
            "FD002", raw_dir=tmp_path / "raw", processed_dir=tmp_path / "p", models_dir=tmp_path / f"m{flag}",
            reports_dir=tmp_path / f"r{flag}", rul_models=["xgboost"], run_failure=False, run_survival=False,
            normalize_conditions=flag, update_registry=False)
        rmse[flag] = training.TrainingPipeline(cfg).run()["rul"]["models"]["xgboost"]["val_RMSE"]
    assert rmse[True] < rmse[False]


# ---------------- benchmark ----------------
def test_benchmark_skips_missing_variants_and_writes_csv(tmp_path):
    write_synthetic_cmapss(tmp_path / "raw", "FD001", n_train=16, n_test=6)
    out = tmp_path / "bench.csv"
    table = training.run_benchmark(
        ["FD001", "FD003"], output_path=out, raw_dir=tmp_path / "raw", processed_dir=tmp_path / "p",
        models_dir=tmp_path / "m", reports_dir=tmp_path / "r", rul_models=["linear_regression"],
        failure_models=["xgboost"], failure_horizons=[30], run_survival=False)
    assert out.exists() and list(table["variant"]) == ["FD001", "FD003"]
    assert table.loc[0, "status"] == "ok" and table.loc[1, "status"].startswith("failed")


# ---------------- drift ----------------
def test_psi_detects_shift_and_ignores_noise():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 2000)
    assert population_stability_index(ref, rng.normal(0, 1, 2000)) < 0.1
    assert population_stability_index(ref, rng.normal(2, 1, 2000)) > 0.25


def test_ks_table_flags_only_shifted_column():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 1000), "b": rng.normal(0, 1, 1000)})
    cur = pd.DataFrame({"a": rng.normal(0, 1, 1000), "b": rng.normal(3, 1, 1000)})
    t = ks_drift_table(ref, cur, ["a", "b"]).set_index("feature")
    assert bool(t.loc["b", "drifted"]) and not bool(t.loc["a", "drifted"])


def test_out_of_range_margin():
    ranges = {"s": {"min": 0.0, "max": 10.0, "mean": 5.0, "std": 1.0}}
    assert out_of_range_sensors(pd.Series({"s": 10.5}), ranges) == []
    assert out_of_range_sensors(pd.Series({"s": 12.0}), ranges) == ["s"]
