"""Mass and background ROIs of the benchmark set. Only the breast and lesion masks are read, never intensities."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from nmccc.names import ROI_SIZE
from nmccc.recon_torchtomo import breast_interior

MASS_LABEL = 2
MAX_PROPOSALS = 10000


def _window(row: int, col: int, shape: tuple[int, int, int]) -> tuple[int, int, bool]:
    top, left = row - ROI_SIZE // 2, col - ROI_SIZE // 2
    fits = top >= 0 and left >= 0 and top + ROI_SIZE <= shape[1] and left + ROI_SIZE <= shape[2]
    return top, left, fits


def _patch(mask: np.ndarray, z: int, top: int, left: int) -> np.ndarray:
    return mask[z, top : top + ROI_SIZE, left : left + ROI_SIZE]


def place_rois(
    phantom: str, breast_mask: ArrayLike, lesion_roi: ArrayLike, *, backgrounds: int = 4, margin: int = 15
) -> list[dict]:
    """One mass ROI at the mass centroid (at least 90% breast) and up to four background ROIs.

    Background ROIs are drawn with a fixed seed per phantom from the breast interior, more than `margin` pixels from
    the breast edge, and contain no lesion voxel.
    """
    breast, lesion = np.asarray(breast_mask, dtype=bool), np.asarray(lesion_roi)
    rois = []

    def add(population: str, name: str, z: int, row: int, col: int, top: int, left: int, accepted: bool = True) -> None:
        coverage = float(_patch(breast, z, top, left).mean()) if accepted else float("nan")
        rois.append(
            {
                "roi_id": f"{phantom}:{name}",
                "phantom": phantom,
                "population": population,
                "z": z,
                "row": row,
                "col": col,
                "top": top,
                "left": left,
                "breast_coverage": coverage,
                "accepted": bool(accepted and coverage >= 0.90),
            }
        )

    voxels = np.argwhere(lesion == MASS_LABEL)
    if not len(voxels):
        raise ValueError(f"{phantom}: no mass voxels")
    z, row, col = (int(v) for v in np.rint(voxels.mean(axis=0)))
    top, left, fits = _window(row, col, breast.shape)
    add("mass", "mass:0", z, row, col, top, left, fits)

    interior = breast_interior(breast, margin)
    pool = np.flatnonzero(interior)
    seed = hashlib.sha256(f"42:{phantom}:breast-background-v1".encode()).digest()
    order = np.random.default_rng(int.from_bytes(seed[:8], "big")).choice(
        pool.size, size=min(pool.size, MAX_PROPOSALS), replace=False
    )
    found = 0
    for index in order:
        if found == backgrounds:
            break
        z, row, col = (int(v) for v in np.unravel_index(pool[index], breast.shape))
        top, left, fits = _window(row, col, breast.shape)
        if fits and _patch(interior, z, top, left).all() and not (_patch(lesion, z, top, left) > 0).any():
            add("background", f"breast_background:{found}", z, row, col, top, left)
            found += 1
    return rois


def crop(volume: np.ndarray, roi: Mapping) -> np.ndarray:
    """Cut one 32 x 32 ROI out of a volume."""
    top, left = int(roi["top"]), int(roi["left"])
    return np.array(volume[int(roi["z"]), top : top + ROI_SIZE, left : left + ROI_SIZE], dtype=np.float32)


def crop_all(volume: np.ndarray, rois: pd.DataFrame) -> np.ndarray:
    """Cut all ROIs of a table out of a volume."""
    return np.stack([crop(volume, roi) for _, roi in rois.iterrows()])
