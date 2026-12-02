"""
PrognosX — shared pipeline helpers
==================================
Training and inference MUST build features identically, otherwise a model sees
different inputs in production than it was trained on (train/serve skew). Both
pipelines therefore go through `build_model_frame` and the same JSON feature spec.
"""
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.config.config import SENSOR_COLUMNS
from src.data.transformation import OperatingConditionNormalizer
from src.features.feature_engineering import build_feature_pipeline
from src.utils.exception import PrognosXException

SPEC_VERSION = 1


def build_model_frame(
    df: pd.DataFrame,
    active_sensors: List[str],
    normalizer: Optional[OperatingConditionNormalizer] = None,
) -> pd.DataFrame:
    """(optional) per-condition normalisation -> engineered features.

    `df` needs `unit_number`, `time_in_cycles`, settings and sensors. Features are
    computed per engine and are causal (only past cycles), so appending cycles
    never changes earlier rows.
    """
    try:
        frame = df
        if normalizer is not None:
            frame = normalizer.transform(frame).drop(columns=["operating_condition"])
        return build_feature_pipeline(frame, active_sensors)
    except Exception as e:
        raise PrognosXException(e, sys)


def last_row_per_engine(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.groupby("unit_number")["time_in_cycles"].idxmax()
    return df.loc[idx].reset_index(drop=True)


def normalizer_from_spec(spec: Dict) -> Optional[OperatingConditionNormalizer]:
    state = spec.get("normalizer")
    return OperatingConditionNormalizer.from_dict(state) if state else None


def save_feature_spec(spec: Dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = dict(spec, spec_version=SPEC_VERSION)
    with open(path, "w") as fh:
        json.dump(spec, fh, indent=2)
    return path


def load_feature_spec(path: Path) -> Dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Feature spec not found: {path}. Run the training pipeline first "
            f"(python -m src.pipelines.training-pipeline --variant <FD00X>)."
        )
    with open(path) as fh:
        return json.load(fh)


__all__ = [
    "SENSOR_COLUMNS", "build_model_frame", "last_row_per_engine", "normalizer_from_spec",
    "save_feature_spec", "load_feature_spec",
]
