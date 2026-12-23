"""Step 3: reconstruct the 25%-dose projections of the 24 evaluation phantoms and crop the ROIs.

Writes the unfiltered volume (input of the U-Nets) and the crops of the seven baselines and the two references.
Needs a GPU.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from common import parser
from nmccc.data import benchmark_path, benchmark_phantoms, config_csv, load
from nmccc.names import FULL_DOSE, IMAGE_SIGMAS, NOISE_FREE, PROJECTION_GAUSS, ROI_SIZE
from nmccc.recon_torchtomo import ReconConfig, os_sart, smooth_image, smooth_projections, support
from nmccc.rois import crop_all

KEYS = ("proj_25", "proj_valid", "sart_full", "noise_free", "breast_mask", "volume_box_mm")
ANNULUS = 23  # pixels; mass ROIs also need support within 7.5 mm of the mass centre


def is_supported(roi: Mapping, seen: np.ndarray, breast: np.ndarray) -> bool:
    """Whether valid rays reach every breast pixel that the ROI needs."""
    if roi["population"] == "mass":
        rows = slice(max(0, roi["row"] - ANNULUS), roi["row"] + ANNULUS + 1)
        columns = slice(max(0, roi["col"] - ANNULUS), roi["col"] + ANNULUS + 1)
    else:
        rows, columns = slice(roi["top"], roi["top"] + ROI_SIZE), slice(roi["left"], roi["left"] + ROI_SIZE)
    return bool(seen[roi["z"]][rows, columns][breast[roi["z"]][rows, columns]].all())


def main() -> None:
    """Run this step."""
    args = parser(__doc__, "benchmark").parse_args()
    config = ReconConfig(backend=args.backend)
    all_rois = config_csv("benchmark_rois.csv")
    for folder in ("volumes", "crops"):
        (args.work / folder).mkdir(parents=True, exist_ok=True)
    for _, row in benchmark_phantoms("evaluation").iterrows():
        out = args.work / "crops" / f"{row['phantom']}_images.npz"
        if out.exists():
            continue
        d = load(benchmark_path(args.benchmark_set, row), *KEYS)
        valid, box, shape = d["proj_valid"].astype(bool), d["volume_box_mm"], d["sart_full"].shape
        smoothed, kept = smooth_projections(d["proj_25"], valid)
        unfiltered = os_sart(d["proj_25"], valid, box, shape, config)
        volumes = {
            FULL_DOSE: d["sart_full"],
            NOISE_FREE: d["noise_free"],
            PROJECTION_GAUSS: os_sart(smoothed, kept, box, shape, config),
            **{name: smooth_image(unfiltered, sigma) for name, sigma in IMAGE_SIGMAS.items()},
        }
        rois = all_rois[all_rois["phantom"] == row["phantom"]]
        seen = support(valid, box, shape, config) & support(kept, box, shape, config)
        supported = [is_supported(roi, seen, d["breast_mask"].astype(bool)) for _, roi in rois.iterrows()]
        if supported != rois["scored"].tolist():
            raise RuntimeError(f"{row['phantom']}: the supported ROIs differ from configs/benchmark_rois.csv")
        rois = rois[rois["scored"]]
        np.savez_compressed(args.work / "volumes" / f"{row['phantom']}_unfiltered.npz", volume=unfiltered)
        crops = {name: crop_all(volume, rois) for name, volume in volumes.items()}
        np.savez(out, roi_ids=rois["roi_id"].to_numpy(str), **crops)
        print(f"{row['phantom']}: {len(rois)} ROIs", flush=True)


if __name__ == "__main__":
    main()
