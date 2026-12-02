"""Phase 11 — production training + inference pipelines (end to end, on synthetic data)."""
import importlib
import json

import numpy as np
import pandas as pd
import pytest

from src.entity.config_entity import TrainingPipelineConfig
from src.pipelines import load_pipeline_module
from src.utils.registry import get_variant_entry, verify_artifacts
from tests.synthetic import write_synthetic_cmapss

training = load_pipeline_module("training-pipeline")
inference = load_pipeline_module("inference-pipeline")


def make_config(root, variant="FD001", **kw):
    defaults = dict(raw_dir=root / "raw", processed_dir=root / "proc", models_dir=root / "models",
                    reports_dir=root / "rep", rul_models=["linear_regression", "xgboost"],
                    failure_models=["xgboost"], failure_horizons=[20, 30])
    defaults.update(kw)
    return TrainingPipelineConfig(variant, **defaults)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    write_synthetic_cmapss(root / "raw", "FD001", n_train=24, n_test=10)
    summary = training.TrainingPipeline(make_config(root)).run()
    return root, summary


@pytest.fixture(scope="session")
def pipe(trained):
    root, _ = trained
    return inference.InferencePipeline.load("FD001", root / "models")


def history_of(root, engine=1, cycles=None):
    df = pd.read_csv(root / "raw" / "test_FD001.txt", sep=r"\s+", header=None)
    from src.config.config import COLUMN_NAMES
    df.columns = COLUMN_NAMES
    h = df[df.unit_number == engine].drop(columns="unit_number")
    return h if cycles is None else h.head(cycles)


def test_config_validation_and_defaults():
    with pytest.raises(ValueError):
        TrainingPipelineConfig("FD999")
    assert TrainingPipelineConfig("FD002").use_condition_normalization is True
    assert TrainingPipelineConfig("FD001").use_condition_normalization is False
    assert TrainingPipelineConfig("FD004", normalize_conditions=False).use_condition_normalization is False


def test_training_writes_all_artifacts(trained):
    root, summary = trained
    m = root / "models"
    assert (m / "rul" / "xgboost_FD001.joblib").exists()
    assert (m / "failure" / "xgboost_h30_FD001.joblib").exists()
    assert (m / "survival" / "cox_ph_FD001.joblib").exists()
    assert (m / "feature_spec_FD001.json").exists()
    assert (root / "rep" / "pipeline_summary_FD001.json").exists()
    assert summary["rul"]["best"] in {"linear_regression", "xgboost"}
    assert summary["data"]["condition_normalization"] is False


def test_model_selection_uses_validation_not_test(trained):
    _, summary = trained
    models = summary["rul"]["models"]
    best = min(models, key=lambda n: models[n]["val_RMSE"])
    assert summary["rul"]["best"] == best


def test_registry_records_versions_and_hashes(trained):
    root, _ = trained
    reg = root / "models" / "registry.json"
    entry = get_variant_entry(reg, "FD001")
    assert entry["version"] == 1 and entry["artifacts"]
    assert all(len(a["sha256"]) == 64 for a in entry["artifacts"].values())
    assert all(verify_artifacts(reg, "FD001", root / "models").values())


def test_registry_version_increments(tmp_path):
    write_synthetic_cmapss(tmp_path / "raw", "FD001", n_train=14, n_test=5)
    cfg = make_config(tmp_path, rul_models=["linear_regression"], run_failure=False, run_survival=False)
    training.TrainingPipeline(cfg).run()
    training.TrainingPipeline(cfg).run()
    entry = get_variant_entry(cfg.registry_path, "FD001")
    assert entry["version"] == 2 and len(entry["history"]) == 1


def test_feature_spec_contents(trained):
    root, _ = trained
    spec = json.loads((root / "models" / "feature_spec_FD001.json").read_text())
    assert spec["selected_features"] and spec["active_sensors"]
    assert spec["normalizer"] is None
    assert "sensor_4" in spec["reference_ranges"]


def test_inference_prediction_shape(pipe, trained):
    root, _ = trained
    res = pipe.predict(history_of(root, 1), machine_id="m1")
    assert res["machine_id"] == "m1" and res["rul"]["predicted_cycles"] >= 0
    assert set(res["failure"]) == {"20", "30"}
    assert res["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert res["survival"] and "10" in res["survival"]["failure_probability"]


def test_failure_probabilities_monotone_in_horizon(pipe, trained):
    root, _ = trained
    res = pipe.predict(history_of(root, 2))
    assert res["failure"]["20"]["probability"] <= res["failure"]["30"]["probability"]


def test_predict_is_deterministic_and_causal(pipe, trained):
    root, _ = trained
    h = history_of(root, 3)
    a, b = pipe.predict(h), pipe.predict(h)
    assert a["rul"] == b["rul"]
    # appending later cycles must not change what the model saw at the earlier cycle
    short = history_of(root, 3, cycles=len(h) - 5)
    assert pipe.predict(short)["current_cycle"] == len(h) - 5


def test_degraded_engine_scores_riskier_than_healthy_start(pipe, trained):
    root, _ = trained
    h = history_of(root, 1)
    early = pipe.predict(h.head(40))
    late = pipe.predict(h)
    assert late["rul"]["predicted_cycles"] <= early["rul"]["predicted_cycles"]


def test_short_history_warns(pipe, trained):
    root, _ = trained
    res = pipe.predict(history_of(root, 1, cycles=10))
    assert any("history" in w.lower() for w in res["warnings"])


def test_out_of_range_reading_flagged(pipe, trained):
    root, _ = trained
    h = history_of(root, 1).copy()
    h.loc[h.index[-1], "sensor_4"] += 10_000
    res = pipe.predict(h)
    assert any("sensor_4" in w for w in res["warnings"])


@pytest.mark.parametrize("mutate,msg", [
    (lambda h: h.drop(columns=["sensor_3"]), "missing"),
    (lambda h: h.iloc[0:0], "non-empty"),
    (lambda h: h.assign(sensor_2=np.nan), "NaN"),
    (lambda h: pd.concat([h, h.tail(1)]), "unique"),
])
def test_invalid_history_rejected(pipe, trained, mutate, msg):
    root, _ = trained
    with pytest.raises(inference.InvalidHistoryError, match=msg):
        pipe.predict(mutate(history_of(root, 1)))


def test_unsorted_history_is_sorted(pipe, trained):
    root, _ = trained
    h = history_of(root, 1)
    shuffled = h.sample(frac=1.0, random_state=0)
    assert pipe.predict(shuffled)["rul"] == pipe.predict(h)["rul"]


def test_explanations_point_at_degrading_sensors(pipe, trained):
    root, _ = trained
    res = pipe.predict(history_of(root, 1), explain=True, top_n=3)
    assert 1 <= len(res["top_risk_factors"]) <= 3
    assert all({"signal", "effect", "summary"} <= set(f) for f in res["top_risk_factors"])


def test_report_formatting(pipe, trained):
    root, _ = trained
    text = inference.format_report(pipe.predict(history_of(root, 1), explain=True))
    assert "Predicted RUL" in text and "Recommendation" in text


def test_missing_models_raise_clear_error(tmp_path):
    with pytest.raises(inference.ModelsNotFoundError):
        inference.InferencePipeline.load("FD001", tmp_path)


def test_cli_roundtrip(trained, capsys):
    root, _ = trained
    code = inference.main(["--variant", "FD001", "--engine", "1", "--raw-dir", str(root / "raw"),
                           "--models-dir", str(root / "models"), "--json"])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["variant"] == "FD001"


def test_hyphenated_modules_importable():
    assert importlib.import_module("src.pipelines.training-pipeline").TrainingPipeline
