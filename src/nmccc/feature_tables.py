"""Build the plain and noise-matched feature tables from ROI crops."""

from __future__ import annotations

from multiprocessing import Pool
from multiprocessing.pool import Pool as WorkerPool
from pathlib import Path

import numpy as np
import pandas as pd

from nmccc.features import extract
from nmccc.names import LEVELS, PANEL, noise_matched_name
from nmccc.ranking import noise_matched_features


def _extract_stack(job: tuple[np.ndarray, float, int]) -> list[dict[str, float]]:
    patches, upper, levels = job
    return [extract(patch, upper, levels) for patch in patches]


def _table(pool: WorkerPool, rois: pd.DataFrame, stacks: list[tuple[dict, np.ndarray]], upper: float) -> pd.DataFrame:
    """Features of (columns, patches) pairs, one row per ROI and gray-level setting."""
    jobs = [(patches, upper, levels) for _, patches in stacks for levels in LEVELS]
    labels = [{**columns, "levels": levels} for columns, _ in stacks for levels in LEVELS]
    parts = []
    for i, (label, values) in enumerate(zip(labels, pool.imap(_extract_stack, jobs))):
        parts.append(pd.concat([rois.reset_index(drop=True), pd.DataFrame(values)], axis=1).assign(**label))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1} of {len(jobs)} image stacks", flush=True)
    return pd.concat(parts, ignore_index=True)


def build(
    rois: pd.DataFrame,
    references: dict[str, np.ndarray],
    candidates: dict[str, np.ndarray],
    noise: dict[str, np.ndarray],
    variants: dict[tuple[str, float], list[int]],
    upper: float,
    jobs: int = 1,
) -> pd.DataFrame:
    """rois: roi_id, phantom, population. references, candidates: {name: (ROI, 32, 32)}. noise: {model: (K, ROI, 32, 32)}.
    variants: {(model, scale): [numbers of realizations to average]}."""
    rois = rois[["roi_id", "phantom", "population"]]
    with Pool(jobs) as pool:
        plain = {**references, **candidates}
        tables = [_table(pool, rois, [({"image": name}, patches) for name, patches in plain.items()], upper)]
        for (model, scale), averages in variants.items():
            print(f"noise model {model}, amplitude {scale:g}", flush=True)
            stacks = [
                ({"candidate": name, "draw": k}, patches + np.float32(scale) * noise[model][k])
                for k in range(max(averages))
                for name, patches in candidates.items()
            ]
            draws = _table(pool, rois, stacks, upper)
            for count in averages:
                mean = noise_matched_features(draws, count)
                mean["image"] = [noise_matched_name(model, name, scale, count) for name in mean["candidate"]]
                tables.append(mean)
    columns = ["roi_id", "phantom", "population", "levels", "image", *PANEL]
    return pd.concat([t[columns] for t in tables], ignore_index=True)


def write(table: pd.DataFrame, path: Path) -> None:
    """Write a gzipped CSV file whose bytes do not depend on the time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
