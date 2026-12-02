"""
PrognosX — Drift and range checks
=================================
* `compute_reference_ranges` / `out_of_range_sensors`: cheap per-request guard
  that flags readings outside the range seen in training.
* `population_stability_index` / `ks_drift_table`: batch drift measures to compare
  a new fleet's sensor distributions against the training distributions.
"""
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config.config import OUT_OF_RANGE_MARGIN, PSI_DRIFT_THRESHOLD


def compute_reference_ranges(df: pd.DataFrame, columns: List[str]) -> Dict[str, Dict[str, float]]:
    return {
        c: {"min": float(df[c].min()), "max": float(df[c].max()),
            "mean": float(df[c].mean()), "std": float(df[c].std(ddof=0))}
        for c in columns
    }


def out_of_range_sensors(latest: pd.Series, ranges: Dict[str, Dict[str, float]],
                         margin: float = OUT_OF_RANGE_MARGIN) -> List[str]:
    """Columns of `latest` further than `margin` x range beyond the training min/max."""
    flagged = []
    for col, r in ranges.items():
        if col not in latest.index or pd.isna(latest[col]):
            continue
        span = max(r["max"] - r["min"], 1e-9)
        if latest[col] < r["min"] - margin * span or latest[col] > r["max"] + margin * span:
            flagged.append(col)
    return flagged


def population_stability_index(reference, current, bins: int = 10) -> float:
    """PSI with quantile bins from the reference sample. <0.1 stable, >0.25 major shift."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-6, None), np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def ks_drift_table(reference: pd.DataFrame, current: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Per-column PSI + two-sample KS statistic; `drifted` uses the PSI threshold."""
    from scipy.stats import ks_2samp

    rows = []
    for c in columns:
        psi = population_stability_index(reference[c], current[c])
        ks = ks_2samp(reference[c], current[c])
        rows.append({"feature": c, "psi": psi, "ks_stat": float(ks.statistic),
                     "ks_pvalue": float(ks.pvalue), "drifted": psi > PSI_DRIFT_THRESHOLD})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
