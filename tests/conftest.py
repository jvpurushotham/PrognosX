"""Shared fixtures for the Phase 8-10 tests (failure risk, survival, explainability).

`degrading_fleet` builds a small synthetic C-MAPSS-shaped fleet in which ONLY
`sensor_4` genuinely degrades (drifts upward, quadratically, toward failure) and
every other sensor is noise. That gives the tests a known ground truth: any
working model/importance method should point at sensor_4.
"""
import numpy as np
import pandas as pd
import pytest

from src.config.config import COLUMN_NAMES, SENSOR_COLUMNS
from src.data.transformation import add_rul_labels_train, engine_train_val_split
from src.features.feature_engineering import build_feature_pipeline

ACTIVE_SENSORS = SENSOR_COLUMNS[:6]


@pytest.fixture(scope="session")
def degrading_fleet():
    rng = np.random.default_rng(0)
    rows = []
    for engine_id in range(1, 41):
        n_cycles = int(rng.integers(130, 220))
        base = rng.random(21) * 50
        for cycle in range(1, n_cycles + 1):
            sensors = base + rng.normal(0, 0.3, 21)
            sensors[3] += (cycle / n_cycles) ** 2 * 12  # sensor_4 is the real signal
            rows.append([engine_id, cycle] + list(rng.normal(0, 0.01, 3)) + list(sensors))
    raw = add_rul_labels_train(pd.DataFrame(rows, columns=COLUMN_NAMES))
    train_raw, val_raw = engine_train_val_split(raw, val_fraction=0.25)
    train = build_feature_pipeline(train_raw, ACTIVE_SENSORS)
    val = build_feature_pipeline(val_raw, ACTIVE_SENSORS)
    candidates = [c for c in train.columns if c not in COLUMN_NAMES + ["RUL", "RUL_clipped"]]
    return {"train": train, "val": val, "features": candidates}
