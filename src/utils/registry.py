"""
PrognosX — Model Registry
=========================
A small JSON file (`models/registry.json`) recording, per dataset variant, which
models were trained, when, with which metrics and the SHA-256 of every artifact.
It is deliberately simple (no MLflow server): it answers "what is deployed and
did the file change?" and keeps a short history of earlier training runs.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from src.config.config import REGISTRY_HISTORY_LIMIT
from src.utils.exception import PrognosXException


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _jsonable(obj):
    """Make metric dicts JSON-safe (numpy scalars, NaN -> None)."""
    import math

    import numpy as np

    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(obj, Path):
        return str(obj)
    return obj


def load_registry(path: Path) -> Dict:
    path = Path(path)
    if not path.exists():
        return {"schema_version": 1, "variants": {}}
    with open(path) as fh:
        return json.load(fh)


def register_variant(path: Path, variant: str, entry: Dict, artifacts: Dict[str, Path]) -> Dict:
    """Add/replace the entry for `variant`, pushing the previous one into history."""
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        reg = load_registry(path)
        previous = reg["variants"].get(variant)
        new_entry = _jsonable(dict(entry))
        new_entry["trained_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        new_entry["artifacts"] = {
            name: {"file": Path(p).name, "sha256": file_sha256(Path(p))}
            for name, p in artifacts.items()
            if Path(p).exists()
        }
        history = []
        if previous:
            history = previous.get("history", [])
            prev = {k: v for k, v in previous.items() if k != "history"}
            history = ([prev] + history)[:REGISTRY_HISTORY_LIMIT]
        new_entry["version"] = (previous or {}).get("version", 0) + 1
        new_entry["history"] = history
        reg["variants"][variant] = new_entry
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w") as fh:
            json.dump(reg, fh, indent=2)
        tmp.replace(path)
        return new_entry
    except Exception as e:
        raise PrognosXException(e, sys)


def get_variant_entry(path: Path, variant: str) -> Optional[Dict]:
    return load_registry(path)["variants"].get(variant)


def verify_artifacts(path: Path, variant: str, models_dir: Path) -> Dict[str, bool]:
    """Recompute hashes and compare with the registry (True = unchanged)."""
    entry = get_variant_entry(path, variant)
    if not entry:
        return {}
    result = {}
    for name, info in entry["artifacts"].items():
        # artifacts live in models_dir or one of its sub-folders
        matches = list(Path(models_dir).rglob(info["file"]))
        result[name] = bool(matches) and file_sha256(matches[0]) == info["sha256"]
    return result
