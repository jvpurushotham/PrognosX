"""Synthetic C-MAPSS-shaped data for TESTS ONLY (the project itself uses the real NASA files).

`write_synthetic_cmapss(dir, variant, ...)` writes train_/test_/RUL_ txt files in the
exact NASA layout (whitespace separated, 26 columns, RUL file one value per line).
Degradation: a few sensors drift toward failure; with several operating conditions
each regime adds a large sensor offset (what normalisation must undo); with two
fault modes, different sensors degrade depending on the engine's mode.
"""
from pathlib import Path

import numpy as np

from src.config.config import RAW_FILENAMES


def make_fleet(n_engines, rng, n_conditions=1, fault_modes=1, cut=False, start_id=1):
    cond_settings = rng.uniform(-1, 1, size=(max(n_conditions, 1), 3)) * [20, 0.5, 40]
    cond_offsets = rng.normal(0, 25, size=(max(n_conditions, 1), 21)) if n_conditions > 1 else np.zeros((1, 21))
    base = rng.random(21) * 50 + 10
    rows, final_rul, modes = [], [], []
    for i in range(n_engines):
        uid = start_id + i
        n = int(rng.integers(130, 230))
        mode = int(rng.integers(0, fault_modes))
        modes.append(mode)
        keep = n if not cut else int(rng.integers(int(n * 0.4), n - 5))
        for c in range(1, keep + 1):
            k = int(rng.integers(0, max(n_conditions, 1)))
            s = base + cond_offsets[k] + rng.normal(0, 0.3, 21)
            frac = (c / n) ** 2
            drivers = [3, 6, 10] if mode == 0 else [1, 8, 12]
            for j, d in enumerate(drivers):
                s[d] += frac * (10 + 3 * j)
            settings = cond_settings[k] + rng.normal(0, 0.002, 3)
            rows.append([uid, c, *settings, *s])
        final_rul.append(n - keep)
    return np.array(rows), final_rul, modes


def write_synthetic_cmapss(directory, variant="FD001", n_train=30, n_test=15, seed=0,
                           n_conditions=1, fault_modes=1):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    names = RAW_FILENAMES[variant]
    # train and test share the same "plant" (same offsets/base) -> generate together, then split
    train, _, _ = make_fleet(n_train, rng, n_conditions, fault_modes, cut=False)
    state = rng.bit_generator.state  # noqa: F841
    test, rul, _ = make_fleet(n_test, np.random.default_rng(seed), n_conditions, fault_modes, cut=True)

    def dump(arr, path):
        with open(path, "w") as fh:
            for r in arr:
                fh.write(" ".join([f"{int(r[0])}", f"{int(r[1])}"] + [f"{v:.4f}" for v in r[2:]]) + " \n")

    dump(train, directory / names["train"])
    dump(test, directory / names["test"])
    (directory / names["rul"]).write_text("\n".join(f"{int(v)} " for v in rul) + "\n")
    return directory
