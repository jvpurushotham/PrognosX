"""
PrognosX — Explainability
============================
Phase 10. Answers the README's three questions:

    Which sensors drive degradation?
    Which sensors drive failure risk?
    What features influence RUL?

with SHAP, permutation importance and built-in feature importance, plus
per-engine "top contributing signals" like the README's example:

    Sensor 11 -> Strong degradation
    Sensor 4  -> Increasing trend

Reading the numbers
-------------------
* **SHAP units follow the model's output**: cycles for RUL regressors, log-odds
  for XGBoost / LightGBM classifiers, probability for Random Forest classifiers.
  Signs only mean something relative to the model: for an RUL regressor a
  POSITIVE SHAP value pushes the predicted RUL UP (engine looks healthier); for
  a failure classifier it pushes failure risk UP. `explain_instance` takes
  `output_means` to translate this into "raises/lowers failure risk".
* **Correlated features share credit.** Engineered features (rolling mean, EMA,
  lag, ...) of one sensor are highly correlated, so importance for a single
  engineered column is split arbitrarily among its siblings. Use
  `aggregate_by_signal` to sum importance back to the underlying sensor before
  drawing conclusions about *sensors*.
* **Importance is not causation**: it describes what the *model* uses.
"""

import re
import sys
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.pipeline import Pipeline
from sksurv.metrics import concordance_index_censored

from src.config.config import (
    PERMUTATION_REPEATS,
    RANDOM_STATE,
    SHAP_BACKGROUND_SAMPLES,
    SHAP_EXPLAIN_SAMPLES,
    TOP_N_FEATURES,
)
from src.utils.exception import PrognosXException
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SIGNAL_RE = re.compile(r"^((?:sensor|setting)_\d+)")

# (regex on feature name, short kind, human description of "this feature is
# pushing the prediction"). Order matters: first match wins.
_FEATURE_KINDS = [
    (re.compile(r"_health_index$"), "health_index", "degradation away from healthy baseline"),
    (re.compile(r"_cumsum_change$"), "cumulative_drift", "cumulative drift since start of life"),
    (re.compile(r"_roll_std_\d+$"), "variance", "high recent variance"),
    (re.compile(r"_slope_\d+$"), "trend", "strong recent trend"),
    (re.compile(r"_roc$"), "rate_of_change", "rapid cycle-to-cycle change"),
    (re.compile(r"_pct_change$"), "pct_change", "large percentage change"),
    (re.compile(r"_roll_mean_\d+$"), "average_level", "shifted average level"),
    (re.compile(r"_ema_\d+$"), "smoothed_level", "shifted smoothed level"),
    (re.compile(r"_roll_(min|max)_\d+$"), "recent_extreme", "extreme recent value"),
    (re.compile(r"_lag_\d+$"), "past_value", "past reading"),
]


def base_signal(feature_name: str) -> str:
    """'sensor_11_roll_std_5' -> 'sensor_11'. Names that don't start with
    sensor_/setting_ are returned unchanged."""
    m = _SIGNAL_RE.match(feature_name)
    return m.group(1) if m else feature_name


def feature_kind(feature_name: str) -> str:
    for pattern, kind, _ in _FEATURE_KINDS:
        if pattern.search(feature_name):
            return kind
    return "current_reading"


def describe_feature(feature_name: str) -> str:
    for pattern, _, text in _FEATURE_KINDS:
        if pattern.search(feature_name):
            return text
    return "current reading"


def pretty_signal(signal: str) -> str:
    """'sensor_11' -> 'Sensor 11'."""
    return signal.replace("_", " ").capitalize()


# ======================================================================
# Built-in feature importance
# ======================================================================
def model_feature_importance(model, feature_names: List[str], normalize: bool = True) -> pd.Series:
    """Native importance: `feature_importances_` for tree models, |coef_| for
    linear ones (inside a Pipeline the final step is used, with inputs assumed
    standardised so coefficients are comparable).

    Tree-gain importance is biased toward high-cardinality / continuous features;
    prefer permutation importance or SHAP when the ranking matters.
    """
    try:
        estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
        if hasattr(estimator, "feature_importances_"):
            values = np.asarray(estimator.feature_importances_, dtype=float)
        elif hasattr(estimator, "coef_"):
            values = np.abs(np.asarray(estimator.coef_, dtype=float)).ravel()
        else:
            raise TypeError(f"{type(estimator).__name__} exposes neither feature_importances_ nor coef_.")
        if len(values) != len(feature_names):
            raise ValueError(f"{len(values)} importances but {len(feature_names)} feature names.")
        s = pd.Series(values, index=list(feature_names))
        if normalize and s.sum() > 0:
            s = s / s.sum()
        return s.sort_values(ascending=False)
    except Exception as e:
        raise PrognosXException(e, sys)


# ======================================================================
# Permutation importance
# ======================================================================
def permutation_importance_table(
    model,
    X: pd.DataFrame,
    y,
    scoring: str = "neg_root_mean_squared_error",
    n_repeats: int = PERMUTATION_REPEATS,
    max_samples: Optional[int] = 3000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Drop in `scoring` when one feature's values are shuffled (higher =
    the model leans on that feature more). Compute it on HELD-OUT data
    (validation engines), not the training set, or it rewards over-fitting.

    Use scoring='neg_root_mean_squared_error' for RUL regressors and
    'average_precision' (PR-AUC) for failure classifiers.
    `max_samples` subsamples rows (reproducibly) to keep this affordable.
    """
    try:
        y = pd.Series(np.asarray(y), index=X.index)
        if max_samples is not None and len(X) > max_samples:
            idx = np.random.default_rng(random_state).choice(len(X), size=max_samples, replace=False)
            X, y = X.iloc[idx], y.iloc[idx]
        result = permutation_importance(
            model, X, y, scoring=scoring, n_repeats=n_repeats, random_state=random_state, n_jobs=-1
        )
        table = pd.DataFrame(
            {"importance_mean": result.importances_mean, "importance_std": result.importances_std},
            index=X.columns,
        )
        return table.sort_values("importance_mean", ascending=False)
    except Exception as e:
        raise PrognosXException(e, sys)


def survival_permutation_importance(
    model,
    X: pd.DataFrame,
    durations,
    events,
    n_repeats: int = PERMUTATION_REPEATS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Permutation importance for a survival model (see `src/models/survival.py`):
    the drop in concordance index when a feature is shuffled."""
    try:
        rng = np.random.default_rng(random_state)
        durations = np.asarray(durations, dtype=float)
        events = np.asarray(events).astype(bool)

        def c_index(frame):
            return concordance_index_censored(events, durations, model.risk_score(frame))[0]

        baseline = c_index(X)
        rows = {}
        for col in model.feature_columns:
            drops = []
            for _ in range(n_repeats):
                shuffled = X.copy()
                shuffled[col] = rng.permutation(shuffled[col].to_numpy())
                drops.append(baseline - c_index(shuffled))
            rows[col] = {"importance_mean": float(np.mean(drops)), "importance_std": float(np.std(drops))}
        table = pd.DataFrame(rows).T
        table.attrs["baseline_c_index"] = float(baseline)
        return table.sort_values("importance_mean", ascending=False)
    except Exception as e:
        raise PrognosXException(e, sys)


# ======================================================================
# SHAP
# ======================================================================
def _positive_class_2d(values) -> np.ndarray:
    """Normalise SHAP output across shap/model versions to (n_samples, n_features)
    for the positive class (or the single output of a regressor)."""
    if isinstance(values, list):
        values = values[1] if len(values) == 2 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1] if values.shape[2] == 2 else values[:, :, 0]
    return values


def _scalar_expected(expected) -> float:
    arr = np.atleast_1d(np.asarray(expected, dtype=float)).ravel()
    return float(arr[1] if len(arr) == 2 else arr[0])


def compute_shap_values(
    model,
    X_explain: pd.DataFrame,
    X_background: Optional[pd.DataFrame] = None,
    max_explain: int = SHAP_EXPLAIN_SAMPLES,
    n_background: int = SHAP_BACKGROUND_SAMPLES,
    random_state: int = RANDOM_STATE,
):
    """SHAP values for tree models (Random Forest / XGBoost / LightGBM) and for
    a scaler+linear `Pipeline` (e.g. the logistic-regression failure model).

    Returns
    -------
    shap_values : ndarray (n_rows, n_features)
    X_used      : the (possibly subsampled) rows actually explained, same columns
    expected    : model's average output (SHAP base value)
    """
    try:
        if len(X_explain) > max_explain:
            idx = np.random.default_rng(random_state).choice(len(X_explain), size=max_explain, replace=False)
            X_used = X_explain.iloc[np.sort(idx)]
        else:
            X_used = X_explain

        if isinstance(model, Pipeline):
            # scaler(+...) -> linear estimator
            transformer, estimator = model[:-1], model.steps[-1][1]
            background = X_background if X_background is not None else X_used
            bg_idx = np.random.default_rng(random_state).choice(
                len(background), size=min(n_background, len(background)), replace=False
            )
            bg_t = pd.DataFrame(transformer.transform(background.iloc[bg_idx]), columns=X_used.columns)
            used_t = pd.DataFrame(transformer.transform(X_used), columns=X_used.columns, index=X_used.index)
            explainer = shap.LinearExplainer(estimator, bg_t)
            values = _positive_class_2d(explainer.shap_values(used_t))
            expected = _scalar_expected(explainer.expected_value)
        else:
            # tree_path_dependent needs no background data and is fast + deterministic
            explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
            with warnings.catch_warnings():
                # shap warns that LightGBM binary output is a list; _positive_class_2d handles it
                warnings.filterwarnings("ignore", message=".*LightGBM binary classifier.*")
                values = _positive_class_2d(explainer.shap_values(X_used))
            expected = _scalar_expected(explainer.expected_value)

        logger.info("Computed SHAP values for %d rows x %d features", values.shape[0], values.shape[1])
        return values, X_used, expected
    except Exception as e:
        raise PrognosXException(e, sys)


def global_shap_importance(shap_values: np.ndarray, feature_names: List[str]) -> pd.Series:
    """Mean |SHAP| per feature: average magnitude of a feature's push on the prediction."""
    return pd.Series(np.abs(shap_values).mean(axis=0), index=list(feature_names)).sort_values(ascending=False)


# ======================================================================
# From features back to sensors
# ======================================================================
def aggregate_by_signal(importance: pd.Series, normalize: bool = True) -> pd.Series:
    """Sum feature-level importance up to the underlying sensor/setting, so the
    rolling/lag/trend/EMA/health-index siblings of one sensor count together."""
    grouped = importance.groupby([base_signal(name) for name in importance.index]).sum()
    if normalize and grouped.sum() > 0:
        grouped = grouped / grouped.sum()
    return grouped.sort_values(ascending=False)


def aggregate_by_kind(importance: pd.Series, normalize: bool = True) -> pd.Series:
    """Same idea by feature TYPE (variance / trend / health_index / ...): which
    kinds of engineered signal does the model rely on?"""
    grouped = importance.groupby([feature_kind(name) for name in importance.index]).sum()
    if normalize and grouped.sum() > 0:
        grouped = grouped / grouped.sum()
    return grouped.sort_values(ascending=False)


def sensor_ranking_table(importances: Dict[str, pd.Series]) -> pd.DataFrame:
    """Combine several importance series (e.g. SHAP, permutation, native) into one
    sensor-level table with each method's share, rank and a consensus ordering.

    `importances` maps a method label -> a feature-level (or sensor-level) Series.
    Agreement across methods is much stronger evidence than any single ranking.
    """
    shares = pd.DataFrame({label: aggregate_by_signal(s.clip(lower=0)) for label, s in importances.items()}).fillna(0.0)
    ranks = shares.rank(ascending=False, method="min")
    out = shares.add_suffix("_share")
    out["mean_share"] = shares.mean(axis=1)
    out["mean_rank"] = ranks.mean(axis=1)
    return out.sort_values("mean_rank")


def sensor_monotonicity(df: pd.DataFrame, sensor_columns: List[str], id_column: str = "unit_number",
                        time_column: str = "time_in_cycles") -> pd.Series:
    """Model-free answer to 'which sensors drive degradation?': for each sensor, the
    average over engines of |Spearman correlation| between cycle number and the
    sensor reading. Near 1 = the sensor drifts steadily as the engine ages; near 0 =
    no consistent trend (noise or constant). Run on training run-to-failure data."""
    scores = {}
    for col in sensor_columns:
        per_engine = []
        for _, g in df.groupby(id_column):
            if g[col].nunique() < 2:
                continue
            rho, _ = spearmanr(g[time_column], g[col])
            if not np.isnan(rho):
                per_engine.append(abs(rho))
        scores[col] = float(np.mean(per_engine)) if per_engine else 0.0
    return pd.Series(scores).sort_values(ascending=False)


# ======================================================================
# Per-engine explanation
# ======================================================================
def explain_instance(
    shap_row: np.ndarray,
    feature_values: pd.Series,
    top_n: int = 5,
    output_means: str = "risk",
) -> pd.DataFrame:
    """Top contributors to ONE prediction.

    Parameters
    ----------
    shap_row : SHAP values for the engine, aligned with `feature_values.index`.
    feature_values : that engine's feature values (index = feature names).
    output_means : 'risk' if a positive SHAP raises failure risk (classifiers,
        survival); 'rul' if it raises predicted RUL (regressors) — in which case a
        positive SHAP LOWERS failure risk and the effect label is flipped.
    """
    if output_means not in ("risk", "rul"):
        raise ValueError("output_means must be 'risk' or 'rul'")
    shap_row = np.asarray(shap_row, dtype=float)
    order = np.argsort(-np.abs(shap_row))[:top_n]
    rows = []
    for i in order:
        name = feature_values.index[i]
        raises_output = shap_row[i] > 0
        raises_risk = raises_output if output_means == "risk" else not raises_output
        rows.append(
            {
                "signal": pretty_signal(base_signal(name)),
                "feature": name,
                "value": float(feature_values.iloc[i]),
                "shap": float(shap_row[i]),
                "effect": "raises failure risk" if raises_risk else "lowers failure risk",
                "description": describe_feature(name),
            }
        )
    return pd.DataFrame(rows)


def summarize_top_signals(contributions: pd.DataFrame, n: int = 3) -> List[str]:
    """Turn `explain_instance` output into README-style one-liners, one per
    *sensor* (a sensor's strongest feature is used), e.g.
    'Sensor 11 — high recent variance (raises failure risk)'."""
    seen, lines = set(), []
    for _, row in contributions.iterrows():
        if row["signal"] in seen:
            continue
        seen.add(row["signal"])
        lines.append(f"{row['signal']} — {row['description']} ({row['effect']})")
        if len(lines) == n:
            break
    return lines


# ======================================================================
# Partial dependence
# ======================================================================
def partial_dependence_table(model, X: pd.DataFrame, feature: str, grid_resolution: int = 20) -> pd.DataFrame:
    """Average model output as `feature` sweeps over its observed range
    (all other features left as observed). Shows the *shape* of a feature's
    effect (monotone? threshold?) that a single importance number hides."""
    try:
        result = partial_dependence(model, X, [feature], grid_resolution=grid_resolution, kind="average")
        return pd.DataFrame({feature: result["grid_values"][0], "average_prediction": result["average"][0]})
    except Exception as e:
        raise PrognosXException(e, sys)


def top_features(series: pd.Series, n: int = TOP_N_FEATURES) -> pd.Series:
    return series.head(n)
