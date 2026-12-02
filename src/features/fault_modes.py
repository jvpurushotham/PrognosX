"""
PrognosX — Fault-mode analysis (Phases 16-17)
=============================================
FD003 and FD004 contain TWO fault modes (HPC degradation and Fan degradation) but the
files do NOT say which engine has which. This module looks for the modes with
unsupervised learning:

  1. summarise every engine by its *degradation signature*: how much each (normalised)
     sensor moved between the early and the late part of its life;
  2. cluster the signatures (KMeans, k = number of modes), judge the split with the
     silhouette score;
  3. describe each cluster by the sensors that separate it.

IMPORTANT: the result is a data-driven hypothesis, not ground truth. A low silhouette
score means the two modes are not cleanly separable from these signatures; the labels
must not be presented as "HPC" / "Fan" without engineering confirmation.
"""
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config.config import CONSTANT_SENSOR_STD_THRESHOLD, RANDOM_STATE, SENSOR_COLUMNS
from src.utils.exception import PrognosXException
from src.utils.logger import get_logger

logger = get_logger(__name__)


def engine_degradation_signatures(
    df: pd.DataFrame, sensor_columns: Optional[List[str]] = None, window_fraction: float = 0.2
) -> pd.DataFrame:
    """One row per engine: mean(last `window_fraction` of life) - mean(first fraction), per sensor.

    Pass NORMALISED sensors for multi-condition data (FD004), otherwise operating-regime
    jumps swamp the degradation signal.
    """
    try:
        cols = [c for c in (sensor_columns or SENSOR_COLUMNS)
                if df[c].std() > CONSTANT_SENSOR_STD_THRESHOLD]
        rows = {}
        for uid, g in df.sort_values(["unit_number", "time_in_cycles"]).groupby("unit_number"):
            k = max(int(len(g) * window_fraction), 3)
            if len(g) < 2 * k:
                continue
            rows[uid] = g[cols].tail(k).mean() - g[cols].head(k).mean()
        sig = pd.DataFrame(rows).T
        sig.index.name = "unit_number"
        return sig
    except Exception as e:
        raise PrognosXException(e, sys)


def cluster_fault_modes(
    signatures: pd.DataFrame, n_modes: int = 2, random_state: int = RANDOM_STATE
) -> Dict:
    """KMeans on standardised signatures.

    Returns labels (Series by engine), silhouette, 2-D PCA coordinates for plotting,
    and the per-mode mean z-score of each sensor.
    """
    try:
        if len(signatures) < max(n_modes * 2, 4):
            raise ValueError(f"Need at least {max(n_modes * 2, 4)} engines to cluster; got {len(signatures)}.")
        Z = StandardScaler().fit_transform(signatures.to_numpy(dtype=float))
        km = KMeans(n_clusters=n_modes, n_init=10, random_state=random_state).fit(Z)
        labels = pd.Series(km.labels_, index=signatures.index, name="fault_mode")
        # relabel so mode 0 is the larger group (stable, readable numbering)
        order = labels.value_counts().index.tolist()
        labels = labels.map({old: new for new, old in enumerate(order)})
        sil = float(silhouette_score(Z, labels)) if labels.nunique() > 1 else float("nan")
        coords = PCA(n_components=2, random_state=random_state).fit_transform(Z)
        z = pd.DataFrame(Z, index=signatures.index, columns=signatures.columns)
        mode_profile = z.groupby(labels).mean()
        return {
            "labels": labels, "silhouette": sil,
            "pca": pd.DataFrame(coords, index=signatures.index, columns=["pc1", "pc2"]),
            "mode_profile": mode_profile,
        }
    except Exception as e:
        raise PrognosXException(e, sys)


def describe_modes(mode_profile: pd.DataFrame, top_n: int = 3) -> Dict[int, List[str]]:
    """Sensors whose mean degradation z-score is most extreme in each mode."""
    out = {}
    for mode, row in mode_profile.iterrows():
        top = row.reindex(row.abs().sort_values(ascending=False).index)[:top_n]
        out[int(mode)] = [f"{s} ({'rises' if v > 0 else 'falls'} more than average, z={v:+.2f})" for s, v in top.items()]
    return out


def silhouette_verdict(score: float) -> str:
    if np.isnan(score):
        return "undefined"
    if score >= 0.5:
        return "clear separation"
    if score >= 0.25:
        return "weak-to-moderate separation (treat modes as a hypothesis)"
    return "no meaningful separation"


def analyze_fault_modes(
    df: pd.DataFrame, sensor_columns: Optional[List[str]] = None, n_modes: int = 2, normalizer=None
) -> Dict:
    """End-to-end: (normalise) -> signatures -> clusters -> description + lifetime per mode.

    `df` is a raw TRAINING frame (all engines run to failure). If `normalizer` is a fitted
    OperatingConditionNormalizer it is applied first (needed for FD004).
    """
    try:
        frame = df
        if normalizer is not None:
            frame = normalizer.transform(df).drop(columns=["operating_condition"])
        sig = engine_degradation_signatures(frame, sensor_columns)
        res = cluster_fault_modes(sig, n_modes)
        lifetimes = df.groupby("unit_number")["time_in_cycles"].max().reindex(sig.index)
        res["signatures"] = sig
        res["descriptions"] = describe_modes(res["mode_profile"])
        res["verdict"] = silhouette_verdict(res["silhouette"])
        res["lifetime_by_mode"] = lifetimes.groupby(res["labels"]).agg(["count", "mean", "std", "min", "max"])
        logger.info("Fault-mode analysis: silhouette=%.3f (%s)", res["silhouette"], res["verdict"])
        return res
    except Exception as e:
        raise PrognosXException(e, sys)
