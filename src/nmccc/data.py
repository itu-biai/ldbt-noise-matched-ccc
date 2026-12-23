"""Access to the two simulated datasets and to the frozen settings in configs/."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def load(path: Path, *keys: str) -> dict[str, np.ndarray]:
    """Read some arrays of one phantom file."""
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in keys if k not in data.files]
        if missing:
            raise KeyError(f"{Path(path).name}: missing {missing}")
        return {k: data[k] for k in keys}


def config_json(name: str) -> dict:
    """Read a settings file from configs/."""
    return json.loads((CONFIGS / name).read_text())


def config_csv(name: str) -> pd.DataFrame:
    """Read a phantom or ROI list from configs/."""
    return pd.read_csv(CONFIGS / name, dtype={"phantom": str})


def benchmark_phantoms(subset: str | None = None) -> pd.DataFrame:
    """phantom, subset (calibration or evaluation), glandular-fraction quartile."""
    table = config_csv("benchmark_phantoms.csv")
    return table if subset is None else table[table["subset"] == subset].reset_index(drop=True)


def benchmark_path(root: Path, row: Mapping) -> Path:
    """File of one phantom of the benchmark set."""
    return Path(root) / row["subset"] / f"{row['phantom']}.npz"


def training_phantoms(role: str) -> pd.DataFrame:
    """phantom, split folder, density and lesion status for the role training, tuning or application."""
    table = config_csv("training_set_phantoms.csv")
    return table[table["role"] == role].reset_index(drop=True)


def training_path(root: Path, row: Mapping) -> Path:
    """File of one phantom of the training set."""
    return Path(root) / row["split"] / f"{row['phantom']}.npz"


def scored_rois(phantom: str | None = None) -> pd.DataFrame:
    """The 22 mass and 96 background ROIs of the evaluation subset that enter the scores."""
    rois = config_csv("benchmark_rois.csv")
    rois = rois[(rois["subset"] == "evaluation") & rois["scored"]]
    return rois.reset_index(drop=True) if phantom is None else rois[rois["phantom"] == phantom].reset_index(drop=True)
