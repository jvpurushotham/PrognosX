"""
PrognosX — Failure Risk Modeling
===================================
Phase 8. Turns the RUL regression problem into near-term failure-risk
classification, per the README:

    RUL <= 30  ->  HIGH failure risk
    "Will this engine fail within the next N cycles?"  for N in 10/20/30/50

Models (README): Logistic Regression, Random Forest, XGBoost, LightGBM.
Metrics (README): Precision, Recall, F1, ROC-AUC, PR-AUC (+ confusion matrix).

Design notes
------------
* Targets are derived from the RAW `RUL` column (not the clipped one). The
  clip ceiling (125) is above every horizon so both would agree, but raw RUL is
  the literal definition "fails within N cycles".
* Failure is the rare/costly class, especially for short horizons (a 10-cycle
  horizon makes only ~5% of training rows positive). Every classifier is
  therefore trained with class weighting, and PR-AUC / Recall are reported
  alongside ROC-AUC (ROC-AUC alone looks flattering on imbalanced data).
* Models are saved per (model, horizon, variant) with the exact feature
  column order, mirroring `src/models/train.py` for the RUL models.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config.config import (
    DEFAULT_FAILURE_HORIZON,
    FAILURE_HORIZONS,
    FAILURE_MODELS_DIR,
    RANDOM_STATE,
    RISK_LEVEL_THRESHOLDS,
)
from src.utils.exception import PrognosXException
from src.utils.logger import get_logger

logger = get_logger(__name__)

FAILURE_MODEL_NAMES = ["logistic_regression", "random_forest", "xgboost", "lightgbm"]


# ----------------------------------------------------------------------
# Targets
# ----------------------------------------------------------------------
def failure_target_name(horizon: int) -> str:
    return f"failure_within_{horizon}"


def make_failure_targets(
    df: pd.DataFrame,
    horizons: List[int] = FAILURE_HORIZONS,
    rul_column: str = "RUL",
) -> pd.DataFrame:
    """Add one binary column per horizon: 1 if RUL <= horizon else 0.

    Rows whose RUL is NaN (e.g. non-final test rows, where NASA supplies no
    ground truth) get NaN in every target column so they can be dropped
    explicitly rather than silently labelled "safe".
    """
    try:
        if rul_column not in df.columns:
            raise KeyError(f"'{rul_column}' column not found; add RUL labels first.")
        df = df.copy()
        for horizon in horizons:
            labels = (df[rul_column] <= horizon).astype(float)
            labels[df[rul_column].isna()] = np.nan
            df[failure_target_name(horizon)] = labels
        logger.info(
            "Created failure targets for horizons %s (positive rate at %d cycles: %.1f%%)",
            horizons,
            DEFAULT_FAILURE_HORIZON if DEFAULT_FAILURE_HORIZON in horizons else horizons[0],
            100 * df[failure_target_name(
                DEFAULT_FAILURE_HORIZON if DEFAULT_FAILURE_HORIZON in horizons else horizons[0]
            )].mean(),
        )
        return df
    except Exception as e:
        raise PrognosXException(e, sys)


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
def get_failure_classifiers(scale_pos_weight: float = 1.0) -> Dict[str, object]:
    """Return unfitted classifiers. `scale_pos_weight` (negatives/positives)
    is used by XGBoost, which has no `class_weight="balanced"` option."""
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000, class_weight="balanced", C=0.5, random_state=RANDOM_STATE
            ),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=300,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=-1,
        ),
    }


def train_failure_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Fit the requested classifiers for ONE horizon's binary target."""
    try:
        y_train = pd.Series(y_train).astype(int)
        n_pos = int(y_train.sum())
        n_neg = int(len(y_train) - n_pos)
        if n_pos == 0 or n_neg == 0:
            raise ValueError(
                f"Target has a single class (positives={n_pos}, negatives={n_neg}); "
                "cannot train a classifier."
            )
        spw = n_neg / n_pos

        all_models = get_failure_classifiers(scale_pos_weight=spw)
        names = model_names or FAILURE_MODEL_NAMES
        fitted = {}
        for name in names:
            logger.info("Training failure classifier '%s' (pos=%d, neg=%d)", name, n_pos, n_neg)
            model = all_models[name]
            model.fit(X_train, y_train)
            fitted[name] = model
        return fitted
    except Exception as e:
        raise PrognosXException(e, sys)


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------
def compute_classification_metrics(
    y_true, y_proba, threshold: float = 0.5
) -> Dict[str, float]:
    """Precision / Recall / F1 at `threshold`, plus threshold-free ROC-AUC and
    PR-AUC and the confusion-matrix counts.

    ROC-AUC / PR-AUC are NaN when `y_true` has only one class (undefined).
    """
    try:
        y_true = np.asarray(y_true).astype(int)
        y_proba = np.asarray(y_proba, dtype=float)
        y_pred = (y_proba >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        single_class = len(np.unique(y_true)) < 2

        return {
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float("nan") if single_class else float(roc_auc_score(y_true, y_proba)),
            "pr_auc": float("nan") if single_class else float(average_precision_score(y_true, y_proba)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "positive_rate": float(y_true.mean()),
            "threshold": float(threshold),
            "n_samples": int(len(y_true)),
        }
    except Exception as e:
        raise PrognosXException(e, sys)


def evaluate_failure_model(model, X, y_true, threshold: float = 0.5) -> Dict[str, float]:
    """Predict failure probability with `model` and score it."""
    try:
        proba = model.predict_proba(X)[:, 1]
        return compute_classification_metrics(y_true, proba, threshold)
    except Exception as e:
        raise PrognosXException(e, sys)


def find_threshold_for_recall(y_true, y_proba, target_recall: float = 0.90) -> float:
    """Highest probability threshold that still reaches `target_recall`.

    Failure is the high-cost event, so operators often fix a minimum recall and
    accept the extra false alarms. Falls back to 0.5 if the target is unreachable
    or there are no positives.
    """
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    if y_true.sum() == 0:
        return 0.5
    best = None
    for t in np.unique(np.round(y_proba, 4))[::-1]:
        recall = ((y_proba >= t) & (y_true == 1)).sum() / y_true.sum()
        if recall >= target_recall:
            best = float(t)
            break
    return best if best is not None else 0.5


def compare_failure_models(results: Dict[str, Dict[str, float]], sort_by: str = "pr_auc") -> pd.DataFrame:
    """{model: metrics} -> table sorted by `sort_by` (best first)."""
    table = pd.DataFrame(results).T
    return table.sort_values(sort_by, ascending=False)


# ----------------------------------------------------------------------
# Risk level + persistence
# ----------------------------------------------------------------------
def probability_to_risk_level(probability: float) -> str:
    """Map a failure probability to LOW / MEDIUM / HIGH using
    `RISK_LEVEL_THRESHOLDS` from config."""
    if probability >= RISK_LEVEL_THRESHOLDS["HIGH"]:
        return "HIGH"
    if probability >= RISK_LEVEL_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    return "LOW"


def save_failure_model(
    model,
    model_name: str,
    horizon: int,
    feature_columns: List[str],
    variant: str = "FD001",
    output_dir: Path = FAILURE_MODELS_DIR,
    threshold: float = 0.5,
) -> Path:
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{model_name}_h{horizon}_{variant}.joblib"
        joblib.dump(
            {
                "model": model,
                "feature_columns": feature_columns,
                "horizon": horizon,
                "threshold": threshold,
            },
            path,
        )
        logger.info("Saved failure model '%s' (horizon=%d) to %s", model_name, horizon, path)
        return path
    except Exception as e:
        raise PrognosXException(e, sys)


def load_failure_model(
    model_name: str,
    horizon: int,
    variant: str = "FD001",
    model_dir: Path = FAILURE_MODELS_DIR,
) -> dict:
    """Load the saved payload: {model, feature_columns, horizon, threshold}."""
    try:
        path = model_dir / f"{model_name}_h{horizon}_{variant}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"No saved failure model at {path}. Train and save it first.")
        return joblib.load(path)
    except Exception as e:
        raise PrognosXException(e, sys)


def predict_failure_probability(
    model_name: str,
    horizon: int,
    X: pd.DataFrame,
    variant: str = "FD001",
    model_dir: Path = FAILURE_MODELS_DIR,
) -> np.ndarray:
    """Probability that each row of `X` fails within `horizon` cycles."""
    try:
        payload = load_failure_model(model_name, horizon, variant, model_dir)
        cols = payload["feature_columns"]
        missing = set(cols) - set(X.columns)
        if missing:
            raise ValueError(f"Input is missing required feature columns: {sorted(missing)}")
        return payload["model"].predict_proba(X[cols])[:, 1]
    except Exception as e:
        raise PrognosXException(e, sys)
