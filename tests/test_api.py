"""Phase 12 — FastAPI service, tested through TestClient against a tiny trained pipeline."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config.config import COLUMN_NAMES
from src.entity.config_entity import TrainingPipelineConfig
from src.pipelines import load_pipeline_module
from tests.synthetic import write_synthetic_cmapss

training = load_pipeline_module("training-pipeline")


@pytest.fixture(scope="session")
def root(tmp_path_factory):
    r = tmp_path_factory.mktemp("api")
    write_synthetic_cmapss(r / "raw", "FD001", n_train=20, n_test=6)
    training.TrainingPipeline(TrainingPipelineConfig(
        "FD001", raw_dir=r / "raw", processed_dir=r / "proc", models_dir=r / "models", reports_dir=r / "rep",
        rul_models=["linear_regression", "xgboost"], failure_models=["xgboost"], failure_horizons=[20, 30],
    )).run()
    return r


@pytest.fixture(scope="session")
def client(root):
    with TestClient(create_app(models_dir=root / "models", variants=["FD001"])) as c:
        yield c


def payload(root, engine=1, cycles=None, **extra):
    df = pd.read_csv(root / "raw" / "test_FD001.txt", sep=r"\s+", header=None)
    df.columns = COLUMN_NAMES
    h = df[df.unit_number == engine].drop(columns="unit_number")
    if cycles:
        h = h.head(cycles)
    return {"machine_id": "M-1", "variant": "FD001", "readings": h.to_dict("records"), **extra}


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["models_loaded"] and "FD001" in body["loaded_variants"]
    assert "X-Request-ID" in r.headers


def test_health_without_models(tmp_path):
    with TestClient(create_app(models_dir=tmp_path, variants=["FD001"])) as c:
        body = c.get("/health").json()
        assert body["status"] == "ok" and body["models_loaded"] is False
        assert c.get("/model/info").status_code == 503


def test_model_info(client):
    body = client.get("/model/info", params={"variant": "FD001"}).json()
    assert body["rul_model"] in {"linear_regression", "xgboost"} and body["failure_horizons"] == [20, 30]


def test_predict_full(client, root):
    r = client.post("/predict", json=payload(root))
    assert r.status_code == 200
    b = r.json()
    assert b["machine_id"] == "M-1" and b["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert b["rul"]["predicted_cycles"] >= 0 and set(b["failure"]) == {"20", "30"} and b["survival"]


def test_predict_rul_only(client, root):
    b = client.post("/predict/rul", json=payload(root)).json()
    assert set(b) == {"machine_id", "variant", "cycles_observed", "current_cycle", "rul", "warnings"}


def test_predict_failure_with_explanations(client, root):
    b = client.post("/predict/failure", json=payload(root, explain=True, top_n=3)).json()
    assert 1 <= len(b["top_risk_factors"]) <= 3 and "recommendation" in b


def test_predict_survival(client, root):
    b = client.post("/predict/survival", json=payload(root)).json()
    assert "10" in b["survival"]["failure_probability"] and len(b["survival"]["survival_curve"]) == 60


def test_missing_field_is_422(client, root):
    p = payload(root)
    del p["readings"][0]["sensor_5"]
    assert client.post("/predict", json=p).status_code == 422


def test_extra_field_is_422(client, root):
    p = payload(root)
    p["readings"][0]["bogus"] = 1
    assert client.post("/predict", json=p).status_code == 422


def test_non_numeric_is_422(client, root):
    p = payload(root)
    p["readings"][0]["sensor_1"] = "abc"
    assert client.post("/predict", json=p).status_code == 422


def test_empty_readings_is_422(client):
    assert client.post("/predict", json={"readings": []}).status_code == 422


def test_duplicate_cycles_is_422_with_message(client, root):
    p = payload(root, cycles=5)
    p["readings"].append(p["readings"][-1])
    r = client.post("/predict", json=p)
    assert r.status_code == 422 and "unique" in r.json()["detail"]


def test_unknown_variant_is_404(client, root):
    assert client.post("/predict", json=payload(root, variant="FD999")).status_code == 404


def test_untrained_variant_is_503_with_hint(client, root):
    r = client.post("/predict", json=payload(root, variant="FD003"))
    assert r.status_code == 503 and "training-pipeline" in r.json()["detail"]


def test_short_history_returns_warning_not_error(client, root):
    b = client.post("/predict", json=payload(root, cycles=8)).json()
    assert any("history" in w.lower() for w in b["warnings"])


def test_openapi_lists_all_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/health", "/model/info", "/predict", "/predict/rul", "/predict/failure", "/predict/survival"):
        assert p in paths
