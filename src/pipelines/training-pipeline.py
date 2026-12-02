"""
PrognosX — Training Pipeline (Phase 11)
=======================================
One command trains everything PrognosX serves for a dataset variant:

    Ingestion -> Validation -> RUL labels -> engine-level split ->
    (operating-condition normalisation) -> feature engineering -> feature selection ->
    RUL models -> failure-risk models -> survival models ->
    evaluation on the NASA test set -> model selection -> saving + registry

Run it from the project root:

    python -m src.pipelines.training-pipeline --variant FD001
    python -m src.pipelines.training-pipeline --variant all          # Phase 15-17 benchmark
    python -m src.pipelines.training-pipeline --variant FD001 --quick

Design decisions (documented, not hidden):
* The production path uses the tree/linear models (fast, explainable, CPU-only).
  The LSTM/GRU/TCN/Transformer models of Phase 7 stay research notebooks.
* Model selection uses VALIDATION engines only; the NASA test set is touched once,
  for the final report. Failure thresholds are also chosen on validation.
* FD002/FD004 (6 operating regimes) are normalised per regime by default; the
  normaliser is fitted on training engines only and stored in the feature spec.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # allows `python src/pipelines/training-pipeline.py`
    sys.path.insert(0, str(ROOT))

from src.config.config import (  # noqa: E402
    COLUMN_NAMES,
    CONSTANT_SENSOR_STD_THRESHOLD,
    DATASET_VARIANTS,
    DEFAULT_FAILURE_HORIZON,
    RUL_CLIP,
    SENSOR_COLUMNS,
    SETTING_COLUMNS,
    SURVIVAL_HORIZONS,
)
from src.data.ingestion import DataIngestion  # noqa: E402
from src.data.transformation import (  # noqa: E402
    OperatingConditionNormalizer,
    add_rul_labels_train,
    attach_test_rul,
    engine_train_val_split,
)
from src.data.validation import DataValidation  # noqa: E402
from src.entity.config_entity import (  # noqa: E402
    DataIngestionConfig,
    DataValidationConfig,
    TrainingPipelineConfig,
)
from src.features.feature_engineering import select_features  # noqa: E402
from src.models.evaluate import compute_metrics  # noqa: E402
from src.models.failure import (  # noqa: E402
    compute_classification_metrics,
    failure_target_name,
    find_threshold_for_recall,
    make_failure_targets,
    save_failure_model,
    train_failure_models,
)
from src.models.survival import (  # noqa: E402
    CoxSurvivalModel,
    RSFSurvivalModel,
    build_survival_dataset,
    build_survival_test_set,
    concordance_index,
    evaluate_survival_model,
    select_survival_features,
)
from src.models.train import save_model, train_baseline_models  # noqa: E402
from src.pipelines.common import (  # noqa: E402
    build_model_frame,
    last_row_per_engine,
    save_feature_spec,
)
from src.utils.drift import compute_reference_ranges  # noqa: E402
from src.utils.exception import PrognosXException  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402
from src.utils.registry import register_variant  # noqa: E402

logger = get_logger("prognosx.training_pipeline")

NON_FEATURE_COLUMNS = COLUMN_NAMES + ["RUL", "RUL_clipped"]


def _library_versions() -> Dict[str, str]:
    import importlib

    out = {"python": sys.version.split()[0]}
    for name in ("numpy", "pandas", "sklearn", "xgboost", "lightgbm", "lifelines", "sksurv"):
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception:  # library missing: record it, never fail the run for this
            out[name] = "not installed"
    return out


class TrainingPipeline:
    """Train, evaluate, select and save all models for ONE dataset variant."""

    def __init__(self, config: TrainingPipelineConfig):
        self.config = config
        self.summary: Dict = {}
        self.artifacts: Dict[str, Path] = {}

    # ------------------------------------------------------------------
    # Stages
    # ------------------------------------------------------------------
    def _ingest_and_validate(self):
        cfg = self.config
        ingestion = DataIngestion(
            DataIngestionConfig(cfg.variant, raw_dir=cfg.raw_dir, processed_dir=cfg.processed_dir)
        )
        data = ingestion.run(persist=cfg.save_processed)
        validator = DataValidation(
            DataValidationConfig(cfg.variant, report_path=cfg.reports_dir / f"validation_{cfg.variant}.json")
        )
        reports = {}
        for name in ("train", "test"):
            report = validator.validate(data[name], dataset_name=name)
            reports[name] = {k: report[k] for k in ("passed", "schema_ok", "num_engines", "constant_sensors")}
            if not report["schema_ok"]:
                raise ValueError(f"{name} data failed schema validation: {report['missing_columns']} "
                                 f"missing, {report['extra_columns']} unexpected")
            if report["has_missing_values"]:
                raise ValueError(f"{name} data contains missing values: {report['missing_value_columns']}")
        self.summary["validation"] = reports
        return data

    def _prepare_features(self, data: Dict[str, pd.DataFrame]):
        cfg = self.config
        train = add_rul_labels_train(data["train"])
        train_raw, val_raw = engine_train_val_split(train, random_state=cfg.random_state)
        test_raw = attach_test_rul(data["test"], data["rul"])

        # Reference ranges come from RAW training readings (what an API client sends).
        range_cols = SETTING_COLUMNS + SENSOR_COLUMNS
        reference_ranges = compute_reference_ranges(train_raw, range_cols)

        normalizer = None
        train_n, val_n, test_n = train_raw, val_raw, test_raw
        if cfg.use_condition_normalization:
            n_cond = DATASET_VARIANTS[cfg.variant]["operating_conditions"]
            normalizer = OperatingConditionNormalizer(n_conditions=max(n_cond, 1), random_state=cfg.random_state)
            normalizer.fit(train_raw, SENSOR_COLUMNS, SETTING_COLUMNS)
            train_n = normalizer.transform(train_raw).drop(columns=["operating_condition"])
            val_n = normalizer.transform(val_raw).drop(columns=["operating_condition"])
            test_n = normalizer.transform(test_raw).drop(columns=["operating_condition"])

        std = train_n[SENSOR_COLUMNS].std()
        active = [s for s in SENSOR_COLUMNS if std[s] > CONSTANT_SENSOR_STD_THRESHOLD]
        if not active:
            raise ValueError("No active (non-constant) sensors found in the training data.")

        # Normalisation already happened above, so the frames go straight to features.
        train_fe = build_model_frame(train_n, active)
        val_fe = build_model_frame(val_n, active)
        test_fe = build_model_frame(test_n, active)

        candidates = [c for c in train_fe.columns if c not in NON_FEATURE_COLUMNS]
        selected = select_features(train_fe, candidates)

        self.summary["data"] = {
            "train_engines": int(train_raw["unit_number"].nunique()),
            "val_engines": int(val_raw["unit_number"].nunique()),
            "test_engines": int(test_raw["unit_number"].nunique()),
            "train_rows": int(len(train_raw)),
            "condition_normalization": normalizer is not None,
            "n_active_sensors": len(active),
            "n_candidate_features": len(candidates),
            "n_selected_features": len(selected),
        }
        return {
            "train_fe": train_fe, "val_fe": val_fe, "test_fe": test_fe,
            "test_last": last_row_per_engine(test_fe),
            "active": active, "selected": selected,
            "normalizer": normalizer, "reference_ranges": reference_ranges,
        }

    def _train_rul(self, ctx) -> Dict:
        cfg = self.config
        sel, train_fe, val_fe, test_last = ctx["selected"], ctx["train_fe"], ctx["val_fe"], ctx["test_last"]
        fitted = train_baseline_models(train_fe[sel], train_fe["RUL_clipped"], cfg.rul_models)

        table: Dict[str, Dict] = {}
        for name, model in fitted.items():
            val_pred = model.predict(val_fe[sel])
            val_metrics = compute_metrics(val_fe["RUL_clipped"], val_pred)
            test_pred = model.predict(test_last[sel])
            table[name] = {
                "val_RMSE": val_metrics["RMSE"],
                "val_MAE": val_metrics["MAE"],
                "test_RMSE": compute_metrics(test_last["RUL"], test_pred)["RMSE"],
                "test_MAE": compute_metrics(test_last["RUL"], test_pred)["MAE"],
                "test_NASA_score": compute_metrics(test_last["RUL"], test_pred)["NASA_score"],
                "test_RMSE_vs_clipped": compute_metrics(test_last["RUL"].clip(upper=RUL_CLIP), test_pred)["RMSE"],
            }
            self.artifacts[f"rul_{name}"] = save_model(model, name, sel, cfg.variant, cfg.rul_dir)

        best = min(table, key=lambda n: table[n]["val_RMSE"])
        pd.DataFrame(table).T.to_csv(self._report_path("pipeline_rul"))
        logger.info("RUL: best model on validation RMSE = %s (%.2f)", best, table[best]["val_RMSE"])
        return {"best": best, "models": table}

    def _train_failure(self, ctx) -> Dict:
        cfg = self.config
        sel = ctx["selected"]
        horizons = cfg.failure_horizons
        train_t = make_failure_targets(ctx["train_fe"], horizons)
        val_t = make_failure_targets(ctx["val_fe"], horizons)
        test_t = make_failure_targets(ctx["test_last"], horizons)

        per_horizon: Dict[str, Dict] = {}
        rows = []
        for h in horizons:
            target = failure_target_name(h)
            y_tr, y_va, y_te = train_t[target].astype(int), val_t[target].astype(int), test_t[target].astype(int)
            try:
                fitted = train_failure_models(train_t[sel], y_tr, cfg.failure_models)
            except PrognosXException as exc:
                logger.warning("Skipping failure horizon %d: %s", h, exc)
                per_horizon[str(h)] = {"skipped": str(exc)}
                continue

            scored = {}
            for name, model in fitted.items():
                p_val = model.predict_proba(val_t[sel])[:, 1]
                thr = find_threshold_for_recall(y_va, p_val, cfg.recall_target)
                val_m = compute_classification_metrics(y_va, p_val, thr)
                test_m = compute_classification_metrics(y_te, model.predict_proba(test_t[sel])[:, 1], thr)
                scored[name] = {"threshold": thr, "val": val_m, "test": test_m}
                self.artifacts[f"failure_{name}_h{h}"] = save_failure_model(
                    model, name, h, sel, cfg.variant, cfg.failure_dir, thr
                )
                rows.append({
                    "horizon": h, "model": name, "threshold": thr,
                    **{f"val_{k}": v for k, v in val_m.items() if not isinstance(v, (list, dict))},
                    **{f"test_{k}": v for k, v in test_m.items() if not isinstance(v, (list, dict))},
                })

            def val_pr_auc(n):
                v = scored[n]["val"].get("pr_auc", np.nan)
                return -1.0 if v is None or np.isnan(v) else v

            best = max(scored, key=val_pr_auc)
            per_horizon[str(h)] = {
                "best": best,
                "threshold": scored[best]["threshold"],
                "val_pr_auc": scored[best]["val"].get("pr_auc"),
                "test_pr_auc": scored[best]["test"].get("pr_auc"),
                "test_recall": scored[best]["test"].get("recall"),
                "test_precision": scored[best]["test"].get("precision"),
                "positive_rate_val": float(y_va.mean()),
            }
            logger.info("Failure h=%d: best=%s val PR-AUC=%s", h, best, per_horizon[str(h)]["val_pr_auc"])
        if rows:
            pd.DataFrame(rows).to_csv(self._report_path("pipeline_failure"), index=False)
        return per_horizon

    def _train_survival(self, ctx) -> Dict:
        cfg = self.config
        surv_train = build_survival_dataset(ctx["train_fe"], random_state=cfg.random_state)
        features = select_survival_features(surv_train, ctx["selected"])
        surv_test = build_survival_test_set(ctx["test_last"])

        # Brier/AUC horizons must lie inside the observed test durations; with few test
        # engines some of the standard horizons fall outside, so keep only valid ones.
        lo, hi = float(surv_test["duration"].min()), float(surv_test["duration"].max())
        eval_horizons = [h for h in SURVIVAL_HORIZONS if lo <= h < hi]

        models = {"cox_ph": CoxSurvivalModel(features), "random_survival_forest": RSFSurvivalModel(features)}
        results: Dict[str, Dict] = {}
        for name, model in models.items():
            try:
                model.fit(surv_train[features], surv_train["duration"], surv_train["event"])
            except Exception as exc:  # one failing survival model must not lose the others
                logger.warning("Survival model %s failed to fit: %s", name, exc)
                results[name] = {"error": str(exc)}
                continue
            self.artifacts[f"survival_{name}"] = model.save(cfg.variant, cfg.survival_dir)
            try:
                metrics = evaluate_survival_model(model, surv_train, surv_train, surv_test, surv_test,
                                                  horizons=eval_horizons)
            except Exception as exc:  # keep the fitted model; fall back to the C-index alone
                logger.warning("Full survival evaluation of %s failed (%s); reporting C-index only", name, exc)
                metrics = {"c_index": concordance_index(model, surv_test, surv_test["duration"].to_numpy(),
                                                        surv_test["event"].to_numpy())}
            results[name] = {k: metrics.get(k) for k in ("c_index", "integrated_brier", "mean_time_dependent_auc")}
        ok = {n: r for n, r in results.items() if "error" not in r and r.get("c_index") is not None}
        best = max(ok, key=lambda n: ok[n]["c_index"]) if ok else None
        pd.DataFrame(results).T.to_csv(self._report_path("pipeline_survival"))
        return {"best": best, "features": features, "models": results}

    # ------------------------------------------------------------------
    def _report_path(self, stem: str) -> Path:
        self.config.reports_dir.mkdir(parents=True, exist_ok=True)
        return self.config.reports_dir / f"{stem}_{self.config.variant}.csv"

    def run(self) -> Dict:
        cfg = self.config
        started = time.time()
        logger.info("=== Training pipeline | %s | normalization=%s ===", cfg.variant, cfg.use_condition_normalization)
        try:
            data = self._ingest_and_validate()
            ctx = self._prepare_features(data)

            rul = self._train_rul(ctx)
            failure = self._train_failure(ctx) if cfg.run_failure else None
            survival = None
            if cfg.run_survival:
                try:
                    survival = self._train_survival(ctx)
                except Exception as exc:  # recorded in the summary and registry, not swallowed silently
                    logger.error("Survival stage failed: %s", exc)
                    survival = {"error": str(exc)}

            spec = {
                "variant": cfg.variant,
                "active_sensors": ctx["active"],
                "selected_features": ctx["selected"],
                "survival_features": (survival or {}).get("features", []),
                "normalizer": ctx["normalizer"].to_dict() if ctx["normalizer"] else None,
                "reference_ranges": ctx["reference_ranges"],
                "rul_clip": RUL_CLIP,
                "rul_best": rul["best"],
                "rul_models": sorted(rul["models"]),
                "failure_horizons": cfg.failure_horizons if failure else [],
                "failure_best": {h: v["best"] for h, v in (failure or {}).items() if "best" in v},
                "failure_thresholds": {h: v["threshold"] for h, v in (failure or {}).items() if "best" in v},
                "survival_best": (survival or {}).get("best"),
                "survival_horizons": SURVIVAL_HORIZONS,
                "default_horizon": DEFAULT_FAILURE_HORIZON,
                "recall_target": cfg.recall_target,
                "libraries": _library_versions(),
            }
            self.artifacts["feature_spec"] = save_feature_spec(spec, cfg.feature_spec_path)

            self.summary.update(
                variant=cfg.variant, rul=rul, failure=failure, survival=survival,
                duration_seconds=round(time.time() - started, 1),
                artifacts={k: str(v) for k, v in self.artifacts.items()},
            )
            if cfg.update_registry:
                entry = {
                    "variant": cfg.variant,
                    "data": self.summary["data"],
                    "rul_best": rul["best"],
                    "rul_test_metrics": rul["models"][rul["best"]],
                    "failure_best": spec["failure_best"],
                    "survival_best": spec["survival_best"],
                    "libraries": spec["libraries"],
                }
                register_variant(cfg.registry_path, cfg.variant, entry, self.artifacts)

            summary_path = cfg.reports_dir / f"pipeline_summary_{cfg.variant}.json"
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            with open(summary_path, "w") as fh:
                json.dump(self.summary, fh, indent=2, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else str(o))
            logger.info("=== Training pipeline finished in %.1fs ===", self.summary["duration_seconds"])
            return self.summary
        except PrognosXException:
            raise
        except Exception as e:
            raise PrognosXException(e, sys)


# ----------------------------------------------------------------------
# Benchmark over all variants (Phases 15-17)
# ----------------------------------------------------------------------
def run_benchmark(
    variants: Optional[List[str]] = None, output_path: Optional[Path] = None, **config_kwargs
) -> pd.DataFrame:
    """Train + evaluate several variants and collect one comparison row each.

    Variants whose raw files are missing are skipped with a warning (so a partial
    download still gives a partial benchmark).
    """
    from src.config.config import METRICS_DIR

    variants = variants or list(DATASET_VARIANTS)
    rows = []
    for variant in variants:
        try:
            summary = TrainingPipeline(TrainingPipelineConfig(variant=variant, **config_kwargs)).run()
        except Exception as exc:
            logger.warning("Benchmark: skipping %s (%s)", variant, exc)
            rows.append({"variant": variant, "status": f"failed: {str(exc)[:120]}"})
            continue
        best = summary["rul"]["best"]
        m = summary["rul"]["models"][best]
        horizon_info = (summary.get("failure") or {}).get(str(DEFAULT_FAILURE_HORIZON), {})
        surv = summary.get("survival") or {}
        surv_best = surv.get("best")
        rows.append({
            "variant": variant, "status": "ok",
            "operating_conditions": DATASET_VARIANTS[variant]["operating_conditions"],
            "fault_modes": DATASET_VARIANTS[variant]["fault_modes"],
            "condition_normalization": summary["data"]["condition_normalization"],
            "n_selected_features": summary["data"]["n_selected_features"],
            "best_rul_model": best,
            "test_RMSE": m["test_RMSE"], "test_MAE": m["test_MAE"], "test_NASA_score": m["test_NASA_score"],
            f"failure_h{DEFAULT_FAILURE_HORIZON}_best": horizon_info.get("best"),
            f"failure_h{DEFAULT_FAILURE_HORIZON}_test_pr_auc": horizon_info.get("test_pr_auc"),
            f"failure_h{DEFAULT_FAILURE_HORIZON}_test_recall": horizon_info.get("test_recall"),
            "survival_best": surv_best,
            "survival_c_index": surv.get("models", {}).get(surv_best, {}).get("c_index") if surv_best else None,
        })
    table = pd.DataFrame(rows)
    out = Path(output_path) if output_path else METRICS_DIR / "benchmark_all_variants.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    logger.info("Benchmark written to %s", out)
    return table


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="PrognosX production training pipeline")
    p.add_argument("--variant", default="FD001", help="FD001..FD004, or 'all' for the benchmark")
    p.add_argument("--raw-dir", default=None, help="folder with the C-MAPSS txt files")
    p.add_argument("--models-dir", default=None, help="where to save models (default: ./models)")
    p.add_argument("--reports-dir", default=None, help="where to write metric CSVs (default: reports/metrics)")
    p.add_argument("--no-failure", action="store_true", help="skip failure-risk models")
    p.add_argument("--no-survival", action="store_true", help="skip survival models")
    p.add_argument("--quick", action="store_true",
                   help="fast smoke run: only random_forest / xgboost for RUL and xgboost for failure")
    norm = p.add_mutually_exclusive_group()
    norm.add_argument("--normalize", dest="normalize", action="store_true", default=None,
                      help="force per-operating-condition normalisation")
    norm.add_argument("--no-normalize", dest="normalize", action="store_false",
                      help="disable per-operating-condition normalisation")
    args = p.parse_args(argv)

    kwargs = {"run_failure": not args.no_failure, "run_survival": not args.no_survival,
              "normalize_conditions": args.normalize}
    for key, attr in (("raw_dir", args.raw_dir), ("models_dir", args.models_dir), ("reports_dir", args.reports_dir)):
        if attr:
            kwargs[key] = Path(attr)
    if args.quick:
        kwargs.update(rul_models=["random_forest", "xgboost"], failure_models=["xgboost"])

    if args.variant.lower() == "all":
        table = run_benchmark(**kwargs)
        print(table.to_string(index=False))
        return 0 if (table["status"] == "ok").any() else 1

    summary = TrainingPipeline(TrainingPipelineConfig(variant=args.variant.upper(), **kwargs)).run()
    best = summary["rul"]["best"]
    print(f"\n{args.variant.upper()}: best RUL model = {best}")
    print(json.dumps(summary["rul"]["models"][best], indent=2))
    print(f"Models saved; registry: {TrainingPipelineConfig(variant=args.variant.upper()).registry_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
