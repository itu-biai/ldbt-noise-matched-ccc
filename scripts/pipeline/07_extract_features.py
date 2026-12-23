"""Step 7: features of the benchmark ROIs for every candidate and noise realization, and the pixel metrics.

Needs PyRadiomics 3.1.0, CPU only. Writes features.csv.gz and pixel_metrics_per_roi.csv.gz for scripts/evaluate.py.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

from common import parser
from nmccc.data import benchmark_phantoms, config_json, scored_rois
from nmccc.feature_tables import build, write
from nmccc.names import BASELINES, CANDIDATES, FULL_DOSE, NOISE_FREE, NOISE_MODELS, UNETS

VARIANTS = {("initial", 1.0): [8], ("adjusted", 1.0): [8], ("calibrated", 1.0): [2, 4, 8]}
VARIANTS |= {("calibrated", 0.5): [8], ("calibrated", 2.0): [8]}


def collect(crops: Path, phantoms: Sequence[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Stack the crops of all phantoms in the order of configs/benchmark_rois.csv."""
    images, noise = {}, {}
    for phantom in phantoms:
        ids = scored_rois(phantom)["roi_id"].tolist()
        for kind, names in (("images", (FULL_DOSE, NOISE_FREE, *BASELINES)), ("unets", UNETS)):
            with np.load(crops / f"{phantom}_{kind}.npz") as d:
                assert d["roi_ids"].tolist() == ids
                for name in names:
                    images.setdefault(name, []).append(d[name])
        for model in NOISE_MODELS:
            with np.load(crops / f"{phantom}_noise_{model}.npz") as d:
                assert d["roi_ids"].tolist() == ids
                noise.setdefault(model, []).append(d["noise"])
    return {k: np.concatenate(v) for k, v in images.items()}, {k: np.concatenate(v, axis=1) for k, v in noise.items()}


def pixel_metrics(rois: pd.DataFrame, images: dict[str, np.ndarray], upper: float) -> pd.DataFrame:
    """MSE, PSNR and SSIM of every candidate and ROI against both references."""
    rows = []
    for i, roi in rois.iterrows():
        for reference in (FULL_DOSE, NOISE_FREE):
            y = images[reference][i].astype(np.float64)
            for name in CANDIDATES:
                x = images[name][i].astype(np.float64)
                mse = float(np.mean((x - y) ** 2))
                ssim = structural_similarity(x, y, win_size=7, data_range=upper, K1=0.01, K2=0.03, gaussian_weights=False)
                values = {"MSE": mse, "PSNR": 10 * np.log10(upper**2 / mse), "SSIM": float(ssim)}
                key = {k: roi[k] for k in ("roi_id", "phantom", "population")}
                rows.append({**key, "reference": reference, "candidate": name, **values})
    return pd.DataFrame(rows)


def main() -> None:
    """Run this step."""
    p = parser(__doc__)
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    args = p.parse_args()
    phantoms = benchmark_phantoms("evaluation")["phantom"]
    rois = pd.concat([scored_rois(p) for p in phantoms], ignore_index=True)
    images, noise = collect(args.work / "crops", phantoms)
    upper, out = config_json("settings.json")["feature_window_upper_per_mm"], args.work / "results" / "benchmark"
    references = {k: images[k] for k in (FULL_DOSE, NOISE_FREE)}
    candidates = {k: images[k] for k in CANDIDATES}
    write(build(rois, references, candidates, noise, VARIANTS, upper, args.jobs), out / "features.csv.gz")
    write(pixel_metrics(rois, images, upper), out / "pixel_metrics_per_roi.csv.gz")


if __name__ == "__main__":
    main()
