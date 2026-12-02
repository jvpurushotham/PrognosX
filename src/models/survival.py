"""
PrognosX — Survival Analysis
===============================
Phase 9. Estimates P(T <= t): the probability an engine fails within t more
cycles, for several horizons t, using

    Cox Proportional Hazards        (lifelines)
    Random Survival Forest          (scikit-survival)

and evaluates them with the Concordance index, Brier score and calibration.

How survival data is built from run-to-failure trajectories
-----------------------------------------------------------
C-MAPSS rows are NOT survival observations out of the box: every training
engine eventually fails, so no row is naturally "censored", and the RUL label
is a countdown rather than a follow-up time. The README asks us to construct
the censoring scenario deliberately instead of feeding RUL in as a duration.

For each engine we draw several observation *snapshots* (a cycle `s` at which we
"look at the engine"). The covariates are that row's engineered features, which
only use history up to `s` (rolling / lag / EMA / cumulative features are all
causal). We then watch the engine for at most `SURVIVAL_FOLLOW_UP` more cycles:

    remaining = failure_cycle - s
    remaining <  follow_up  ->  duration = remaining,   event = 1  (failed inside the window)
    remaining >= follow_up  ->  duration = follow_up,   event = 0  (censored: still alive
                                                                    when follow-up ended)

Failure must fall strictly inside the window: an engine failing exactly at the
window edge is treated as censored, otherwise an "event" would tie with every
censored case at the same instant and make the censoring weights (IPCW) used by
the Brier score and time-dependent AUC degenerate.

This is administrative right-censoring and is exactly what a maintenance team
experiences: you only observe an engine for a finite window. Several snapshots
come from the same engine, so splits MUST be engine-level (use the train / val
engine splits from Phase 4) — never split snapshots at random.

For the real C-MAPSS test set, each test engine contributes ONE snapshot (its
last observed cycle) with the NASA-supplied RUL as the remaining time, censored
at the same follow-up window.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import (
    brier_score,
    concordance_index_censored,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sksurv.util import Surv

from src.config.config import (
    COX_PENALIZER,
    RANDOM_STATE,
    SURVIVAL_FOLLOW_UP,
    SURVIVAL_HORIZONS,
    SURVIVAL_MAX_FEATURES,
    SURVIVAL_MODELS_DIR,
    SURVIVAL_SNAPSHOTS_PER_ENGINE,
)
from src.utils.exception import PrognosXException
from src.utils.logger import get_logger

logger = get_logger(__name__)

DURATION_COL = "duration"
EVENT_COL = "event"


# ======================================================================
# Survival dataset construction
# ======================================================================
def build_survival_dataset(
    df: pd.DataFrame,
    n_snapshots: int = SURVIVAL_SNAPSHOTS_PER_ENGINE,
    follow_up: int = SURVIVAL_FOLLOW_UP,
    random_state: int = RANDOM_STATE,
    min_cycle: int = 10,
) -> pd.DataFrame:
    """Turn full run-to-failure training trajectories into a survival table.

    `df` must contain `unit_number`, `time_in_cycles` and the raw `RUL` column
    (see `add_rul_labels_train`). One output row = one (engine, snapshot) pair
    holding all original feature columns plus `duration`, `event` and
    `snapshot_cycle`.

    Snapshots are drawn uniformly (without replacement) from cycles
    `min_cycle .. failure_cycle - 1`, so every duration is >= 1. Engines with
    fewer eligible cycles than `n_snapshots` contribute all of them.
    """
    try:
        for col in ("unit_number", "time_in_cycles", "RUL"):
            if col not in df.columns:
                raise KeyError(f"Column '{col}' is required to build a survival dataset.")

        rng = np.random.default_rng(random_state)
        pieces = []
        for engine_id, group in df.groupby("unit_number"):
            group = group.sort_values("time_in_cycles")
            # RUL >= 1 guarantees duration >= 1 (RUL == 0 is the failure row itself).
            eligible = group[(group["time_in_cycles"] >= min_cycle) & (group["RUL"] >= 1)]
            if eligible.empty:
                continue
            k = min(n_snapshots, len(eligible))
            chosen = eligible.iloc[np.sort(rng.choice(len(eligible), size=k, replace=False))]
            pieces.append(chosen)

        if not pieces:
            raise ValueError("No eligible snapshots could be drawn; check min_cycle / RUL labels.")

        surv = pd.concat(pieces, ignore_index=True)
        remaining = surv["RUL"].to_numpy(dtype=float)
        surv[EVENT_COL] = (remaining < follow_up).astype(int)
        surv[DURATION_COL] = np.minimum(remaining, follow_up)
        surv["snapshot_cycle"] = surv["time_in_cycles"]

        logger.info(
            "Built survival dataset: %d snapshots from %d engines, "
            "%.1f%% events / %.1f%% censored (follow-up=%d cycles)",
            len(surv), surv["unit_number"].nunique(),
            100 * surv[EVENT_COL].mean(), 100 * (1 - surv[EVENT_COL].mean()), follow_up,
        )
        return surv
    except Exception as e:
        raise PrognosXException(e, sys)


def build_survival_test_set(
    test_df: pd.DataFrame, follow_up: int = SURVIVAL_FOLLOW_UP
) -> pd.DataFrame:
    """One snapshot per real test engine: its LAST observed cycle, with NASA's
    ground-truth RUL as the remaining time (censored at `follow_up`).

    `test_df` must already carry the NASA RUL on each engine's last row
    (see `attach_test_rul`); rows without a RUL are ignored.
    """
    try:
        labeled = test_df[test_df["RUL"].notna()].copy()
        if labeled.empty:
            raise ValueError("No labeled rows found: attach NASA test RUL first.")
        # Test RUL can be 0 for an engine failing right at the cut-off; durations must be > 0.
        remaining = labeled["RUL"].to_numpy(dtype=float).clip(min=1.0)
        labeled[EVENT_COL] = (remaining < follow_up).astype(int)
        labeled[DURATION_COL] = np.minimum(remaining, follow_up)
        labeled["snapshot_cycle"] = labeled["time_in_cycles"]
        return labeled.reset_index(drop=True)
    except Exception as e:
        raise PrognosXException(e, sys)


def select_survival_features(
    surv_df: pd.DataFrame,
    candidate_columns: List[str],
    max_features: int = SURVIVAL_MAX_FEATURES,
    redundancy_threshold: float = 0.90,
) -> List[str]:
    """Pick a small, non-redundant feature set for survival models.

    Cox PH is fragile with hundreds of collinear columns, so we (1) rank
    candidates by |Spearman correlation| with the follow-up duration and
    (2) greedily keep a feature only if it is not >`redundancy_threshold`
    correlated with one already kept. Fit on TRAINING snapshots only.
    """
    try:
        usable = [c for c in candidate_columns if surv_df[c].std() > 1e-9]
        scores = {}
        for col in usable:
            rho, _ = spearmanr(surv_df[col], surv_df[DURATION_COL])
            scores[col] = 0.0 if np.isnan(rho) else abs(rho)
        ranked = sorted(scores, key=scores.get, reverse=True)

        corr = surv_df[usable].corr().abs()
        chosen: List[str] = []
        for col in ranked:
            if len(chosen) >= max_features:
                break
            if all(corr.loc[col, kept] <= redundancy_threshold for kept in chosen):
                chosen.append(col)

        logger.info("Survival feature selection: %d candidates -> %d chosen", len(candidate_columns), len(chosen))
        return chosen
    except Exception as e:
        raise PrognosXException(e, sys)


# ======================================================================
# Models
# ======================================================================
def _interp_step(times: np.ndarray, values: np.ndarray, horizons: List[int], fill_before: float) -> np.ndarray:
    """Evaluate a right-continuous step function at `horizons` (flat beyond the
    last time; `fill_before` before the first)."""
    out = np.empty(len(horizons))
    for i, h in enumerate(horizons):
        idx = np.searchsorted(times, h, side="right") - 1
        out[i] = fill_before if idx < 0 else values[idx]
    return out


class _BaseSurvivalModel:
    """Shared plumbing: scaling, feature order, horizon tables, persistence."""

    name = "base"

    def __init__(self, feature_columns: List[str]):
        self.feature_columns = list(feature_columns)
        self.scaler = StandardScaler()
        self.fitted = False

    # -- to be implemented by subclasses -------------------------------
    def _fit(self, X_scaled: pd.DataFrame, durations: np.ndarray, events: np.ndarray): ...
    def _survival(self, X_scaled: pd.DataFrame, horizons: List[int]) -> np.ndarray: ...
    def _cumulative_hazard(self, X_scaled: pd.DataFrame, horizons: List[int]) -> np.ndarray: ...
    def _risk(self, X_scaled: pd.DataFrame) -> np.ndarray: ...

    # -- public API -----------------------------------------------------
    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns) - set(X.columns)
        if missing:
            raise ValueError(f"Input is missing required feature columns: {sorted(missing)}")
        return pd.DataFrame(
            self.scaler.transform(X[self.feature_columns]),
            columns=self.feature_columns,
            index=X.index,
        )

    def fit(self, X: pd.DataFrame, durations, events):
        try:
            durations = np.asarray(durations, dtype=float)
            events = np.asarray(events).astype(int)
            if (durations <= 0).any():
                raise ValueError("All durations must be > 0.")
            if events.sum() == 0:
                raise ValueError("No observed events: survival models need at least one failure.")
            Xs = pd.DataFrame(
                self.scaler.fit_transform(X[self.feature_columns]),
                columns=self.feature_columns,
                index=X.index,
            )
            self._fit(Xs, durations, events)
            self.fitted = True
            logger.info("Fitted %s on %d snapshots (%d events)", self.name, len(X), int(events.sum()))
            return self
        except Exception as e:
            raise PrognosXException(e, sys)

    def survival_probabilities(self, X: pd.DataFrame, horizons: List[int] = SURVIVAL_HORIZONS) -> pd.DataFrame:
        """P(T > t): probability of still running t cycles from now. Rows = samples."""
        arr = self._survival(self._prepare(X), list(horizons))
        return pd.DataFrame(np.clip(arr, 0.0, 1.0), index=X.index, columns=[f"S({h})" for h in horizons])

    def failure_probabilities(self, X: pd.DataFrame, horizons: List[int] = SURVIVAL_HORIZONS) -> pd.DataFrame:
        """P(T <= t) = 1 - S(t): the README's 'failure probability at horizon t'."""
        surv = self.survival_probabilities(X, horizons)
        out = 1.0 - surv
        out.columns = [f"P(fail<={h})" for h in horizons]
        return out

    def cumulative_hazard(self, X: pd.DataFrame, horizons: List[int] = SURVIVAL_HORIZONS) -> pd.DataFrame:
        arr = self._cumulative_hazard(self._prepare(X), list(horizons))
        return pd.DataFrame(arr, index=X.index, columns=[f"H({h})" for h in horizons])

    def hazard_estimates(self, X: pd.DataFrame, horizons: List[int] = SURVIVAL_HORIZONS) -> pd.DataFrame:
        """Average hazard rate per cycle inside each interval between horizons:
        (H(t_k) - H(t_{k-1})) / (t_k - t_{k-1}), with t_0 = 0."""
        horizons = list(horizons)
        cum = self.cumulative_hazard(X, horizons).to_numpy()
        prev = np.hstack([np.zeros((cum.shape[0], 1)), cum[:, :-1]])
        widths = np.diff([0] + horizons)
        rates = (cum - prev) / widths
        cols = [f"hazard({a}-{b})" for a, b in zip([0] + horizons[:-1], horizons)]
        return pd.DataFrame(np.clip(rates, 0, None), index=X.index, columns=cols)

    def risk_score(self, X: pd.DataFrame) -> np.ndarray:
        """Higher = fails sooner. Used for the concordance index."""
        return np.asarray(self._risk(self._prepare(X)), dtype=float)

    def survival_curves(self, X: pd.DataFrame, max_horizon: int = SURVIVAL_FOLLOW_UP) -> pd.DataFrame:
        """S(t) for every cycle 1..max_horizon. Rows = cycles, columns = samples.
        Handy for plotting risk curves."""
        grid = list(range(1, max_horizon + 1))
        arr = np.clip(self._survival(self._prepare(X), grid), 0, 1)
        return pd.DataFrame(arr.T, index=pd.Index(grid, name="cycles_ahead"), columns=X.index)

    # -- persistence ----------------------------------------------------
    def save(self, variant: str = "FD001", output_dir: Path = SURVIVAL_MODELS_DIR) -> Path:
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            path = output_dir / f"{self.name}_{variant}.joblib"
            joblib.dump(self, path)
            logger.info("Saved %s to %s", self.name, path)
            return path
        except Exception as e:
            raise PrognosXException(e, sys)

    @staticmethod
    def load(name: str, variant: str = "FD001", model_dir: Path = SURVIVAL_MODELS_DIR):
        try:
            path = model_dir / f"{name}_{variant}.joblib"
            if not path.exists():
                raise FileNotFoundError(f"No saved survival model at {path}.")
            return joblib.load(path)
        except Exception as e:
            raise PrognosXException(e, sys)


class CoxSurvivalModel(_BaseSurvivalModel):
    """Cox Proportional Hazards (lifelines) with an L2 penalty and scaled inputs."""

    name = "cox_ph"

    def __init__(self, feature_columns: List[str], penalizer: float = COX_PENALIZER):
        super().__init__(feature_columns)
        self.penalizer = penalizer
        self.model = CoxPHFitter(penalizer=penalizer)

    def _fit(self, Xs, durations, events):
        data = Xs.copy()
        data[DURATION_COL] = durations
        data[EVENT_COL] = events
        self.model.fit(data, duration_col=DURATION_COL, event_col=EVENT_COL)

    def _survival(self, Xs, horizons):
        sf = self.model.predict_survival_function(Xs, times=horizons)
        return sf.to_numpy().T

    def _cumulative_hazard(self, Xs, horizons):
        ch = self.model.predict_cumulative_hazard(Xs, times=horizons)
        return ch.to_numpy().T

    def _risk(self, Xs):
        return self.model.predict_partial_hazard(Xs).to_numpy().ravel()

    def hazard_ratios(self) -> pd.DataFrame:
        """exp(coef) per standardised feature: >1 raises hazard (sooner failure),
        <1 lowers it. Per ONE standard deviation increase of the feature."""
        summary = self.model.summary
        out = pd.DataFrame(
            {
                "coef": summary["coef"],
                "hazard_ratio": summary["exp(coef)"],
                "p_value": summary["p"],
            }
        )
        return out.reindex(out["coef"].abs().sort_values(ascending=False).index)


class RSFSurvivalModel(_BaseSurvivalModel):
    """Random Survival Forest (scikit-survival)."""

    name = "random_survival_forest"

    def __init__(
        self,
        feature_columns: List[str],
        n_estimators: int = 200,
        min_samples_leaf: int = 10,
        max_features="sqrt",
    ):
        super().__init__(feature_columns)
        self.model = RandomSurvivalForest(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )

    def _fit(self, Xs, durations, events):
        y = Surv.from_arrays(event=events.astype(bool), time=durations)
        self.model.fit(Xs, y)

    def _survival(self, Xs, horizons):
        fns = self.model.predict_survival_function(Xs)
        return np.vstack([_interp_step(fn.x, fn.y, horizons, fill_before=1.0) for fn in fns])

    def _cumulative_hazard(self, Xs, horizons):
        fns = self.model.predict_cumulative_hazard_function(Xs)
        return np.vstack([_interp_step(fn.x, fn.y, horizons, fill_before=0.0) for fn in fns])

    def _risk(self, Xs):
        return self.model.predict(Xs)


# ======================================================================
# Evaluation
# ======================================================================
def concordance_index(model: _BaseSurvivalModel, X: pd.DataFrame, durations, events) -> float:
    """Harrell's C-index: 0.5 = random ordering, 1.0 = perfect."""
    try:
        risk = model.risk_score(X)
        return float(
            concordance_index_censored(np.asarray(events).astype(bool), np.asarray(durations, dtype=float), risk)[0]
        )
    except Exception as e:
        raise PrognosXException(e, sys)


def brier_scores(
    model: _BaseSurvivalModel,
    X_test: pd.DataFrame,
    durations_test,
    events_test,
    durations_train,
    events_train,
    horizons: List[int] = SURVIVAL_HORIZONS,
) -> Tuple[pd.Series, float]:
    """IPCW Brier score at each horizon (lower is better; ~0.25 is an
    uninformative 50/50 guess) plus the integrated Brier score over the horizon range.

    `horizons` must be strictly inside the observed test follow-up range, which
    holds when max(horizons) < SURVIVAL_FOLLOW_UP.
    """
    try:
        y_train = Surv.from_arrays(np.asarray(events_train).astype(bool), np.asarray(durations_train, dtype=float))
        y_test = Surv.from_arrays(np.asarray(events_test).astype(bool), np.asarray(durations_test, dtype=float))
        est = model.survival_probabilities(X_test, horizons).to_numpy()
        _, scores = brier_score(y_train, y_test, est, horizons)
        ibs = float(integrated_brier_score(y_train, y_test, est, horizons))
        return pd.Series(scores, index=[f"BS({h})" for h in horizons]), ibs
    except Exception as e:
        raise PrognosXException(e, sys)


def time_dependent_auc(
    model: _BaseSurvivalModel,
    X_test: pd.DataFrame,
    durations_test,
    events_test,
    durations_train,
    events_train,
    horizons: List[int] = SURVIVAL_HORIZONS,
) -> Tuple[pd.Series, float]:
    """Cumulative/dynamic AUC at each horizon (can the risk score separate
    engines failing by t from those surviving past t?) and its mean."""
    try:
        y_train = Surv.from_arrays(np.asarray(events_train).astype(bool), np.asarray(durations_train, dtype=float))
        y_test = Surv.from_arrays(np.asarray(events_test).astype(bool), np.asarray(durations_test, dtype=float))
        auc, mean_auc = cumulative_dynamic_auc(y_train, y_test, model.risk_score(X_test), horizons)
        return pd.Series(auc, index=[f"AUC({h})" for h in horizons]), float(mean_auc)
    except Exception as e:
        raise PrognosXException(e, sys)


def calibration_table(
    durations,
    events,
    predicted_failure_prob,
    horizon: int,
    n_bins: int = 5,
) -> pd.DataFrame:
    """Calibration at one horizon: bin samples by predicted P(fail<=horizon),
    then compare the bin's mean prediction with the *observed* failure fraction.

    The observed fraction uses a Kaplan–Meier estimate inside each bin (1 - S_KM(h)),
    so censored snapshots are handled properly instead of being counted as survivors
    or dropped. A well calibrated model has mean_predicted ~= observed_km.
    """
    try:
        durations = np.asarray(durations, dtype=float)
        events = np.asarray(events).astype(int)
        pred = np.asarray(predicted_failure_prob, dtype=float)

        # rank-based qcut so ties don't collapse bins
        bins = pd.qcut(pd.Series(pred).rank(method="first"), q=min(n_bins, len(pred)), labels=False)
        rows = []
        for b in sorted(bins.unique()):
            mask = (bins == b).to_numpy()
            km = KaplanMeierFitter().fit(durations[mask], events[mask])
            observed = 1.0 - float(km.predict(horizon))
            rows.append(
                {
                    "horizon": horizon,
                    "bin": int(b) + 1,
                    "n": int(mask.sum()),
                    "mean_predicted": float(pred[mask].mean()),
                    "observed_km": observed,
                }
            )
        table = pd.DataFrame(rows)
        table["abs_error"] = (table["mean_predicted"] - table["observed_km"]).abs()
        return table
    except Exception as e:
        raise PrognosXException(e, sys)


def evaluate_survival_model(
    model: _BaseSurvivalModel,
    X_train: pd.DataFrame,
    surv_train: pd.DataFrame,
    X_test: pd.DataFrame,
    surv_test: pd.DataFrame,
    horizons: List[int] = SURVIVAL_HORIZONS,
) -> Dict[str, float]:
    """One-call summary: C-index, integrated Brier score, mean time-dependent AUC,
    plus per-horizon Brier scores. `X_*` are the feature frames, `surv_*` carry
    `duration` / `event`."""
    try:
        d_tr, e_tr = surv_train[DURATION_COL].to_numpy(), surv_train[EVENT_COL].to_numpy()
        d_te, e_te = surv_test[DURATION_COL].to_numpy(), surv_test[EVENT_COL].to_numpy()

        result = {"c_index": concordance_index(model, X_test, d_te, e_te)}
        bs, ibs = brier_scores(model, X_test, d_te, e_te, d_tr, e_tr, horizons)
        result["integrated_brier"] = ibs
        result.update(bs.to_dict())
        try:
            _, mean_auc = time_dependent_auc(model, X_test, d_te, e_te, d_tr, e_tr, horizons)
            result["mean_time_dependent_auc"] = mean_auc
        except Exception as auc_err:  # AUC needs both classes at each horizon
            logger.warning("Time-dependent AUC unavailable: %s", auc_err)
            result["mean_time_dependent_auc"] = float("nan")
        result["n_samples"] = int(len(surv_test))
        result["event_rate"] = float(e_te.mean())
        return result
    except Exception as e:
        raise PrognosXException(e, sys)


def kaplan_meier_baseline(durations, events, horizons: List[int] = SURVIVAL_HORIZONS) -> pd.Series:
    """Population-average P(fail<=t) with no covariates — the 'no model' reference
    any survival model should beat."""
    km = KaplanMeierFitter().fit(np.asarray(durations, dtype=float), np.asarray(events).astype(int))
    return pd.Series({f"P(fail<={h})": 1.0 - float(km.predict(h)) for h in horizons})
