"""Step 8: the 32 phantoms without a noise-free image (paper appendix): crops, noise and features.

Needs a GPU, the ASTRA toolbox and PyRadiomics 3.1.0. Writes features.csv.gz for scripts/evaluate.py.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import parser, results_folder
from nmccc.data import config_csv, config_json, load, training_path, training_phantoms
from nmccc.feature_tables import build, write
from nmccc.names import FULL_DOSE, PROJECTION_GAUSS
from nmccc.noise_models import KEYS, simulate
from nmccc.recon_torchtomo import ReconConfig, breast_interior, os_sart, smooth_image, smooth_projections
from nmccc.rois import crop_all

SIGMAS = {"unfiltered": 0.0, "image_gauss_0.50": 0.5, "image_gauss_1.00": 1.0}
MODELS = ("calibrated", "adjusted")


def process(path: Path, phantom: str, rois: pd.DataFrame, draws: int, margin: int, backend: str) -> dict[str, np.ndarray]:
    """Crops of the candidates, the full-dose image and the simulated noise of one phantom."""
    d = load(path, *KEYS, "proj_25")
    valid, box, shape, config = d["proj_valid"], d["volume_box_mm"], d["sart_full"].shape, ReconConfig(backend=backend)
    unfiltered = os_sart(d["proj_25"], valid, box, shape, config)
    crops = {name: crop_all(smooth_image(unfiltered, sigma), rois) for name, sigma in SIGMAS.items()}
    crops[PROJECTION_GAUSS] = crop_all(os_sart(*smooth_projections(d["proj_25"], valid), box, shape, config), rois)
    crops[FULL_DOSE] = crop_all(d["sart_full"], rois)
    for model in MODELS:
        base, simulated = simulate(model, phantom, d, draws=draws, application=True, backend=backend)
        if model == "calibrated":  # how well the reconstructor reproduces the stored full-dose image
            interior = breast_interior(d["breast_mask"], margin)
            noise_rms = np.sqrt(np.mean([s[interior].var() for s in simulated]))
            difference = (base - d["sart_full"])[interior].astype(np.float64)
            crops["reconstruction_check"] = np.sqrt(np.mean(difference**2)) / noise_rms
        crops[f"noise_{model}"] = np.stack([crop_all(s, rois) for s in simulated])
    return crops


def main() -> None:
    """Run this step."""
    p = parser(__doc__, "training")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    args = p.parse_args()
    settings, all_rois = config_json("settings.json"), config_csv("application_rois.csv")
    folder = args.work / "application_crops"
    folder.mkdir(parents=True, exist_ok=True)
    rois, crops, checks = [], {}, []
    for _, row in training_phantoms("application").iterrows():
        own = all_rois[all_rois["phantom"] == row["phantom"]]
        cache = folder / f"{row['phantom']}.npz"
        if not cache.exists():
            path = training_path(args.training_set, row)
            np.savez(
                cache,
                **process(path, row["phantom"], own, settings["draws"], settings["interior_margin_pixels"], args.backend),
            )
            print(row["phantom"], flush=True)
        rois.append(own)
        with np.load(cache) as d:
            checks.append(
                {
                    "phantom": row["phantom"],
                    "reconstruction_difference_over_simulated_noise": float(d["reconstruction_check"]),
                }
            )
            for name in set(d.files) - {"reconstruction_check"}:
                crops.setdefault(name, []).append(d[name])
    pd.DataFrame(checks).to_csv(results_folder(args, "application") / "reconstruction_check.csv", index=False)
    stacked = {k: np.concatenate(v, axis=1 if k.startswith("noise_") else 0) for k, v in crops.items()}
    table = build(
        pd.concat(rois, ignore_index=True),
        {FULL_DOSE: stacked[FULL_DOSE]},
        {name: stacked[name] for name in (*SIGMAS, PROJECTION_GAUSS)},
        {model: stacked[f"noise_{model}"] for model in MODELS},
        {(model, 1.0): [settings["draws"]] for model in MODELS},
        settings["application_window_upper_per_mm"],
        args.jobs,
    )
    write(table, args.work / "results" / "application" / "features.csv.gz")


if __name__ == "__main__":
    main()
