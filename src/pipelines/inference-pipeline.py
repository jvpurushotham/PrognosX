"""
PrognosX — Inference Pipeline (Phase 11)
========================================
Turns the raw sensor history of ONE machine into a maintenance decision:

    validate history -> (normalise) -> engineered features -> last cycle ->
    RUL | failure probability per horizon | survival curve | risk level |
    recommendation | top risk factors | warnings

    python -m src.pipelines.inference-pipeline --variant FD001 --engine 24
    python -m src.pipelines.inference-pipeline --variant FD001 --engine 24 --cycles 120 --json

Notes for honest interpretation
* RUL models are trained on a target capped at 125 cycles: a healthy engine is
  reported as "about 125 or more", not as an exact long horizon.
* Failure probabilities come from CLASS-WEIGHTED classifiers; they are risk SCORES
  (rank-correct, tuned for recall), not calibrated frequencies. The survival
  probabilities are the calibrated companion (see notebook 09).
* Features such as the health index are computed from the first cycle of the engine's
  life, so send the full history whenever possible (short histories raise a warning).
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config.config import (  # noqa: E402
    DEFAULT_FAILURE_HORIZON,
    EXPLAIN_MODEL_PREFERENCE,
    MAX_HISTORY_CYCLES,
    MIN_HISTORY_CYCLES,
    RISK_RECOMMENDATIONS,
    SENSOR_COLUMNS,
    SETTING_COLUMNS,
    SURVIVAL_FOLLOW_UP,
)
from src.entity.config_entity import InferencePipelineConfig  # noqa: E402
from src.models.explain import compute_shap_values, explain_instance  # noqa: E402
from src.models.failure import load_failure_model, probability_to_risk_level  # noqa: E402
from src.models.predict import load_model  # noqa: E402
from src.models.survival import _BaseSurvivalModel  # noqa: E402
from src.pipelines.common import build_model_frame, load_feature_spec, normalizer_from_spec  # noqa: E402
from src.utils.drift import out_of_range_sensors  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402
from src.utils.registry import get_variant_entry  # noqa: E402

logger = get_logger("prognosx.inference_pipeline")

REQUIRED_COLUMNS = ["time_in_cycles"] + SETTING_COLUMNS + SENSOR_COLUMNS


class InvalidHistoryError(ValueError):
    """The submitted sensor history cannot be scored (the caller's fault, not the server's)."""


class ModelsNotFoundError(FileNotFoundError):
    """No trained artifacts exist for the requested variant."""


class InferencePipeline:
    """Load one variant's artifacts once, then score many machines."""

    def __init__(self, config: InferencePipelineConfig, spec: Dict, rul_model, rul_columns: List[str],
                 failure_models: Dict[int, Dict], survival_model: Optional[_BaseSurvivalModel],
                 registry_entry: Optional[Dict] = None):
        self.config = config
        self.variant = config.variant
        self.spec = spec
        self.normalizer = normalizer_from_spec(spec)
        self.active_sensors: List[str] = spec["active_sensors"]
        self.rul_model = rul_model
        self.rul_columns = rul_columns
        self.failure_models = failure_models            # {horizon: payload}
        self.survival_model = survival_model
        self.registry_entry = registry_entry or {}
        self._explain_cache: Dict[str, Optional[Dict]] = {}

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, variant: str = "FD001", models_dir: Optional[Path] = None) -> "InferencePipeline":
        config = InferencePipelineConfig(variant=variant) if models_dir is None else \
            InferencePipelineConfig(variant=variant, models_dir=Path(models_dir))
        try:
            spec = load_feature_spec(config.feature_spec_path)
        except FileNotFoundError as exc:
            raise ModelsNotFoundError(str(exc)) from exc

        try:
            rul_model, rul_cols = load_model(spec["rul_best"], variant, config.rul_dir)
        except Exception as exc:
            raise ModelsNotFoundError(f"RUL model '{spec['rul_best']}' for {variant} not loadable: {exc}") from exc

        failure_models: Dict[int, Dict] = {}
        for h, name in spec.get("failure_best", {}).items():
            try:
                failure_models[int(h)] = {"name": name, **load_failure_model(name, int(h), variant, config.failure_dir)}
            except Exception as exc:
                logger.warning("Failure model %s h=%s unavailable: %s", name, h, exc)

        survival_model = None
        if spec.get("survival_best"):
            try:
                survival_model = _BaseSurvivalModel.load(spec["survival_best"], variant, config.survival_dir)
            except Exception as exc:
                logger.warning("Survival model unavailable: %s", exc)

        entry = get_variant_entry(config.registry_path, variant) if config.registry_path.exists() else None
        logger.info("Loaded inference pipeline for %s (RUL=%s, failure horizons=%s, survival=%s)",
                    variant, spec["rul_best"], sorted(failure_models), spec.get("survival_best"))
        return cls(config, spec, rul_model, rul_cols, failure_models, survival_model, entry)

    # ------------------------------------------------------------------
    @property
    def model_info(self) -> Dict:
        return {
            "variant": self.variant,
            "version": self.registry_entry.get("version"),
            "trained_at": self.registry_entry.get("trained_at"),
            "rul_model": self.spec["rul_best"],
            "failure_models": {str(h): p["name"] for h, p in sorted(self.failure_models.items())},
            "survival_model": self.spec.get("survival_best") if self.survival_model is not None else None,
            "condition_normalization": self.normalizer is not None,
            "n_features": len(self.rul_columns),
            "rul_clip": self.spec.get("rul_clip"),
            "failure_horizons": sorted(self.failure_models),
            "min_history_cycles": MIN_HISTORY_CYCLES,
        }

    # ------------------------------------------------------------------
    def validate_history(self, history: pd.DataFrame) -> pd.DataFrame:
        """Check and standardise the incoming history; returns a clean, sorted copy."""
        if not isinstance(history, pd.DataFrame) or history.empty:
            raise InvalidHistoryError("history must be a non-empty table of readings.")
        missing = [c for c in REQUIRED_COLUMNS if c not in history.columns]
        if missing:
            raise InvalidHistoryError(f"missing required columns: {missing}")
        if len(history) > MAX_HISTORY_CYCLES:
            raise InvalidHistoryError(f"history has {len(history)} rows; the maximum is {MAX_HISTORY_CYCLES}.")
        df = history[REQUIRED_COLUMNS].copy()
        try:
            df = df.apply(pd.to_numeric, errors="raise")
        except (ValueError, TypeError) as exc:
            raise InvalidHistoryError(f"all readings must be numeric: {exc}") from exc
        values = df.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            bad = df.columns[~np.isfinite(values).all(axis=0)].tolist()
            raise InvalidHistoryError(f"NaN/inf values found in: {bad}")
        df = df.sort_values("time_in_cycles").reset_index(drop=True)
        if df["time_in_cycles"].duplicated().any():
            raise InvalidHistoryError("time_in_cycles must be unique (one row per cycle).")
        df.insert(0, "unit_number", 1)
        return df

    def _latest_features(self, df: pd.DataFrame) -> pd.DataFrame:
        fe = build_model_frame(df, self.active_sensors, self.normalizer)
        return fe.iloc[[-1]]

    # ------------------------------------------------------------------
    def predict(self, history: pd.DataFrame, explain: bool = False, top_n: int = 5,
                machine_id: Optional[str] = None) -> Dict:
        df = self.validate_history(history)
        n_cycles = len(df)
        row = self._latest_features(df)
        warnings: List[str] = []

        if n_cycles < MIN_HISTORY_CYCLES:
            warnings.append(
                f"Only {n_cycles} cycles of history (recommended >= {MIN_HISTORY_CYCLES}); "
                "rolling and cumulative features are less reliable, treat the result with caution."
            )
        raw_latest = df.iloc[-1]
        flagged = out_of_range_sensors(raw_latest, self.spec.get("reference_ranges", {}))
        if flagged:
            warnings.append(f"Readings outside the training range (possible sensor fault or drift): {flagged}")

        # --- RUL ---------------------------------------------------------
        rul_pred = float(max(self.rul_model.predict(row[self.rul_columns])[0], 0.0))
        clip = self.spec.get("rul_clip")
        rul = {"predicted_cycles": round(rul_pred, 1), "model": self.spec["rul_best"],
               "capped_at": clip, "at_cap": bool(clip and rul_pred >= clip - 1)}
        if rul["at_cap"]:
            warnings.append(f"Predicted RUL is at the training cap ({clip} cycles): read it as '{clip} or more'.")

        # --- failure probabilities --------------------------------------
        failure: Dict[str, Dict] = {}
        running = 0.0
        for h in sorted(self.failure_models):
            payload = self.failure_models[h]
            p = float(payload["model"].predict_proba(row[payload["feature_columns"]])[:, 1][0])
            running = max(running, p)  # P(fail within 10) cannot exceed P(fail within 20)
            failure[str(h)] = {
                "probability": round(running, 4),
                "alert": bool(running >= payload["threshold"]),
                "threshold": round(float(payload["threshold"]), 4),
                "model": payload["name"],
            }

        # --- survival ----------------------------------------------------
        survival = None
        if self.survival_model is not None:
            try:
                X = row[self.survival_model.feature_columns]
                fp = self.survival_model.failure_probabilities(X)
                curve = self.survival_model.survival_curves(X, SURVIVAL_FOLLOW_UP).iloc[:, 0]
                survival = {
                    "model": self.survival_model.name,
                    "failure_probability": {c[len("P(fail<="):-1]: round(float(v), 4) for c, v in fp.iloc[0].items()},
                    "survival_curve": {int(t): round(float(s), 4) for t, s in curve.items()},
                }
            except Exception as exc:
                logger.warning("Survival scoring failed: %s", exc)
                warnings.append("Survival estimate unavailable for this request.")

        # --- risk level + recommendation --------------------------------
        headline_h = DEFAULT_FAILURE_HORIZON if str(DEFAULT_FAILURE_HORIZON) in failure else (
            int(next(iter(failure))) if failure else None)
        if headline_h is not None:
            prob = failure[str(headline_h)]["probability"]
            level = probability_to_risk_level(prob)
            basis = f"P(failure within {headline_h} cycles) = {prob:.0%}"
        else:  # no failure models trained: fall back to RUL thresholds
            level = "HIGH" if rul_pred <= 30 else "MEDIUM" if rul_pred <= 60 else "LOW"
            basis = f"predicted RUL = {rul_pred:.0f} cycles"
        result = {
            "machine_id": machine_id,
            "variant": self.variant,
            "cycles_observed": n_cycles,
            "current_cycle": int(df["time_in_cycles"].iloc[-1]),
            "rul": rul,
            "failure": failure,
            "survival": survival,
            "risk_level": level,
            "risk_basis": basis,
            "recommendation": RISK_RECOMMENDATIONS[level],
            "top_risk_factors": [],
            "warnings": warnings,
            "model_version": self.registry_entry.get("version"),
        }
        if explain:
            result["top_risk_factors"], note = self._explain(row, headline_h, top_n)
            if note:
                result["warnings"].append(note)
        return result

    # ------------------------------------------------------------------
    def _explain_model(self, horizon: int) -> Optional[Dict]:
        """A tree classifier for this horizon (SHAP on a one-row logistic model is degenerate)."""
        key = str(horizon)
        if key in self._explain_cache:
            return self._explain_cache[key]
        chosen = None
        best = self.failure_models.get(horizon)
        if best is not None and not hasattr(best["model"], "steps"):
            chosen = best
        else:
            for name in EXPLAIN_MODEL_PREFERENCE:
                try:
                    chosen = {"name": name, **load_failure_model(name, horizon, self.variant, self.config.failure_dir)}
                    break
                except Exception:
                    continue
        self._explain_cache[key] = chosen
        return chosen

    def _explain(self, row: pd.DataFrame, horizon: Optional[int], top_n: int):
        if horizon is None:
            return [], "Explanations need a failure model; none is available."
        payload = self._explain_model(horizon)
        if payload is None:
            return [], "No tree-based failure model available to explain this prediction."
        try:
            cols = payload["feature_columns"]
            shap_values, X_used, _ = compute_shap_values(payload["model"], row[cols])
            contrib = explain_instance(shap_values[0], X_used.iloc[0], top_n=top_n * 3)
            seen, factors = set(), []
            for _, r in contrib.iterrows():
                if r["signal"] in seen:
                    continue
                seen.add(r["signal"])
                factors.append({"signal": r["signal"], "description": r["description"], "effect": r["effect"],
                                "value": round(float(r["value"]), 4), "shap": round(float(r["shap"]), 4),
                                "summary": f"{r['signal']} — {r['description']} ({r['effect']})"})
                if len(factors) == top_n:
                    break
            return factors, None
        except Exception as exc:
            logger.warning("Explanation failed: %s", exc)
            return [], "Explanation unavailable for this request."


# ----------------------------------------------------------------------
# Presentation
# ----------------------------------------------------------------------
def format_report(result: Dict) -> str:
    bar = "=" * 58
    lines = [bar, f" PrognosX health report — {result['variant']}"
             + (f" — machine {result['machine_id']}" if result.get("machine_id") else ""), bar,
             f" Cycles observed     : {result['cycles_observed']} (current cycle {result['current_cycle']})",
             f" Predicted RUL       : {result['rul']['predicted_cycles']} cycles"
             + ("  (capped: read as '>= %s')" % result["rul"]["capped_at"] if result["rul"]["at_cap"] else ""),
             f" Risk level          : {result['risk_level']}  ({result['risk_basis']})"]
    for h, f in result["failure"].items():
        lines.append(f"   P(fail <= {h:>2} cyc)  : {f['probability']:.1%}  {'ALERT' if f['alert'] else ''}".rstrip())
    if result.get("survival"):
        fp = result["survival"]["failure_probability"]
        lines.append(" Survival model     : " + ", ".join(f"t={t}:{p:.0%}" for t, p in fp.items()))
    if result["top_risk_factors"]:
        lines.append(" Top risk factors:")
        lines += [f"   - {f['summary']}" for f in result["top_risk_factors"]]
    lines.append(f" Recommendation      : {result['recommendation']}")
    for w in result["warnings"]:
        lines.append(f" ! {w}")
    lines.append(bar)
    return "\n".join(lines)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    from src.data.ingestion import DataIngestion
    from src.entity.config_entity import DataIngestionConfig

    p = argparse.ArgumentParser(description="Score one engine from the C-MAPSS files with trained PrognosX models")
    p.add_argument("--variant", default="FD001")
    p.add_argument("--engine", type=int, default=1, help="unit_number to score")
    p.add_argument("--split", choices=["test", "train"], default="test")
    p.add_argument("--cycles", type=int, default=None, help="only use the first N cycles of the engine")
    p.add_argument("--raw-dir", default=None)
    p.add_argument("--models-dir", default=None)
    p.add_argument("--explain", action="store_true", help="include top risk factors (SHAP)")
    p.add_argument("--json", action="store_true", help="print the raw JSON result")
    args = p.parse_args(argv)

    variant = args.variant.upper()
    ing_kwargs = {"raw_dir": Path(args.raw_dir)} if args.raw_dir else {}
    ing = DataIngestion(DataIngestionConfig(variant, **ing_kwargs))
    try:
        frame = ing.load_test() if args.split == "test" else ing.load_train()
    except Exception as exc:
        print(f"Could not read the {variant} {args.split} file: {exc}", file=sys.stderr)
        return 2
    history = frame[frame["unit_number"] == args.engine]
    if history.empty:
        print(f"Engine {args.engine} not found in the {args.split} file.", file=sys.stderr)
        return 2
    if args.cycles:
        history = history[history["time_in_cycles"] <= args.cycles]

    try:
        pipe = InferencePipeline.load(variant, args.models_dir)
    except ModelsNotFoundError as exc:
        print(f"{exc}", file=sys.stderr)
        return 3
    result = pipe.predict(history.drop(columns=["unit_number"]), explain=args.explain, machine_id=str(args.engine))
    print(json.dumps(result, indent=2) if args.json else format_report(result))
    if args.split == "test" and not args.cycles:
        truth = ing.load_rul()
        t = truth.loc[truth["unit_number"] == args.engine, "RUL"]
        if len(t) and not args.json:
            print(f" (NASA ground-truth RUL for this test engine: {int(t.iloc[0])} cycles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
