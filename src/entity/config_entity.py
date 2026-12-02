"""
PrognosX — Configuration Entities
====================================
Typed dataclasses that describe the inputs/outputs of each
pipeline stage. Keeping these separate from config.py lets
pipelines (train/inference) build stage-specific config objects
without importing global state everywhere.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from src.config.config import (
    DATASET_VARIANTS,
    FAILURE_HORIZONS,
    METRICS_DIR,
    MODELS_DIR,
    PIPELINE_RECALL_TARGET,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    RAW_FILENAMES,
)


@dataclass
class DataIngestionConfig:
    """Configuration for loading a single C-MAPSS dataset variant."""

    variant: str  # e.g. "FD001"
    raw_dir: Path = RAW_DATA_DIR
    processed_dir: Path = PROCESSED_DATA_DIR

    @property
    def train_path(self) -> Path:
        return self.raw_dir / RAW_FILENAMES[self.variant]["train"]

    @property
    def test_path(self) -> Path:
        return self.raw_dir / RAW_FILENAMES[self.variant]["test"]

    @property
    def rul_path(self) -> Path:
        return self.raw_dir / RAW_FILENAMES[self.variant]["rul"]

    @property
    def processed_train_path(self) -> Path:
        return self.processed_dir / f"train_{self.variant}.parquet"

    @property
    def processed_test_path(self) -> Path:
        return self.processed_dir / f"test_{self.variant}.parquet"

    @property
    def processed_rul_path(self) -> Path:
        return self.processed_dir / f"RUL_{self.variant}.parquet"


@dataclass
class DataValidationConfig:
    """Configuration for validating an ingested C-MAPSS dataframe."""

    variant: str
    expected_columns: List[str] = field(default_factory=list)
    report_path: Path = None  # type: ignore

    def __post_init__(self):
        if self.report_path is None:
            self.report_path = (
                PROCESSED_DATA_DIR / f"validation_report_{self.variant}.json"
            )


@dataclass
class TrainingPipelineConfig:
    """Everything the production training pipeline needs for ONE dataset variant.

    Every output location can be redirected (tests and notebooks point these at
    temporary folders), so running the pipeline never has to touch `models/`.
    """

    variant: str = "FD001"
    raw_dir: Path = RAW_DATA_DIR
    processed_dir: Path = PROCESSED_DATA_DIR
    models_dir: Path = MODELS_DIR
    reports_dir: Path = METRICS_DIR
    # None -> normalise per operating condition only for variants that have
    # more than one (FD002 / FD004). True / False forces it (Phase 15 ablation).
    normalize_conditions: Optional[bool] = None
    run_failure: bool = True
    run_survival: bool = True
    rul_models: Optional[List[str]] = None        # None -> all four baselines
    failure_models: Optional[List[str]] = None    # None -> all four classifiers
    failure_horizons: List[int] = field(default_factory=lambda: list(FAILURE_HORIZONS))
    recall_target: float = PIPELINE_RECALL_TARGET
    random_state: int = RANDOM_STATE
    save_processed: bool = False                  # also write feature parquet files
    update_registry: bool = True

    def __post_init__(self):
        if self.variant not in DATASET_VARIANTS:
            raise ValueError(f"Unknown variant '{self.variant}'. Choose from {list(DATASET_VARIANTS)}")
        self.raw_dir = Path(self.raw_dir)
        self.processed_dir = Path(self.processed_dir)
        self.models_dir = Path(self.models_dir)
        self.reports_dir = Path(self.reports_dir)

    # -- derived locations ------------------------------------------------
    @property
    def rul_dir(self) -> Path:
        return self.models_dir / "rul"

    @property
    def failure_dir(self) -> Path:
        return self.models_dir / "failure"

    @property
    def survival_dir(self) -> Path:
        return self.models_dir / "survival"

    @property
    def feature_spec_path(self) -> Path:
        return self.models_dir / f"feature_spec_{self.variant}.json"

    @property
    def registry_path(self) -> Path:
        return self.models_dir / "registry.json"

    @property
    def use_condition_normalization(self) -> bool:
        if self.normalize_conditions is not None:
            return bool(self.normalize_conditions)
        return DATASET_VARIANTS[self.variant]["operating_conditions"] > 1


@dataclass
class InferencePipelineConfig:
    """Where a trained variant's artifacts live."""

    variant: str = "FD001"
    models_dir: Path = MODELS_DIR

    def __post_init__(self):
        self.models_dir = Path(self.models_dir)

    @property
    def rul_dir(self) -> Path:
        return self.models_dir / "rul"

    @property
    def failure_dir(self) -> Path:
        return self.models_dir / "failure"

    @property
    def survival_dir(self) -> Path:
        return self.models_dir / "survival"

    @property
    def feature_spec_path(self) -> Path:
        return self.models_dir / f"feature_spec_{self.variant}.json"

    @property
    def registry_path(self) -> Path:
        return self.models_dir / "registry.json"
