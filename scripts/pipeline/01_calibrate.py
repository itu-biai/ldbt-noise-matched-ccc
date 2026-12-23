"""Step 1 (optional): derive the frozen settings from the eight calibration phantoms.

Places the ROIs, sets the feature window, checks that all 12 features are usable on the full-dose images, measures the
bias of the noise-free images and fits the variance scale of the initial and calibrated noise models. The results are
compared with configs/, which every later step reads. Needs PyRadiomics, CPU only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import parser, results_folder
from nmccc import noise
from nmccc.data import benchmark_path, benchmark_phantoms, config_csv, config_json, load
from nmccc.features import extract
from nmccc.ranking import eligible_features
from nmccc.recon_torchtomo import breast_interior
from nmccc.rois import crop, place_rois

PIXELS_PER_PHANTOM = 400_000
SCAN_KEYS = ("proj_full", "proj_full_repeat", "proj_noise_free", "proj_valid", "photons_per_pixel", "electronic_sigma")


def variance_scale(
    root: Path, phantoms: pd.DataFrame, excluded_views: dict[str, list[int]] | None = None, use_footprint: bool = False
) -> tuple[tuple[float, float], list[str]]:
    """s(p) = a + b p from the repeat scans. Phantoms whose two scans disagree in variance are left out."""
    rng, pooled, kept = np.random.default_rng(42), [], []
    for _, row in phantoms.iterrows():
        d = load(benchmark_path(root, row), *SCAN_KEYS)
        p1, p2 = d["proj_full"].astype(np.float64), d["proj_full_repeat"].astype(np.float64)
        mask = noise.footprint(d["proj_valid"], p1, p2) if use_footprint else d["proj_valid"].astype(bool)
        for view in (excluded_views or {}).get(row["phantom"], []):
            mask[view] = False
        mean = 0.5 * (p1 + p2)
        mask &= mean > 0.05
        measured = noise.scan_difference_noise(p1, p2)
        ratio = measured[mask].var() / (p1 - d["proj_noise_free"].astype(np.float64))[mask].var()
        if not 0.8 <= ratio <= 1.25:
            continue
        kept.append(row["phantom"])
        pixels = np.flatnonzero(mask)
        pick = rng.choice(pixels, size=min(PIXELS_PER_PHANTOM, pixels.size), replace=False)
        p = mean.ravel()[pick]
        model = noise.model_variance(p, float(d["photons_per_pixel"]), float(d["electronic_sigma"]))
        pooled.append((p, measured.ravel()[pick], model))
    return noise.fit_variance_scale(*map(np.concatenate, zip(*pooled))), kept


def main() -> None:
    """Run this step."""
    args = parser(__doc__, "benchmark").parse_args()
    root, calibration = args.benchmark_set, benchmark_phantoms("calibration")
    settings, models = config_json("settings.json"), config_json("noise_models.json")
    margin = settings["interior_margin_pixels"]

    rois = []
    for _, row in benchmark_phantoms().iterrows():
        d = load(benchmark_path(root, row), "breast_mask", "lesion_roi")
        rois += place_rois(row["phantom"], d["breast_mask"], d["lesion_roi"], margin=margin)
    rois = pd.DataFrame(rois).set_index("roi_id")
    frozen = config_csv("benchmark_rois.csv").set_index("roi_id")
    columns = ["z", "row", "col", "top", "left"]
    print("ROI positions match configs/:", rois[columns].sort_index().equals(frozen[columns].sort_index()))

    args.work.mkdir(parents=True, exist_ok=True)
    p995, patches, bias = [], [], []
    for _, row in calibration.iterrows():
        d = load(benchmark_path(root, row), "sart_full", "sart_full_repeat", "noise_free", "breast_mask")
        interior = breast_interior(d["breast_mask"], margin)
        p995.append(float(np.percentile(d["sart_full"][interior], 99.5)))
        regions = {"interior": interior, "edge": d["breast_mask"].astype(bool) & ~interior}
        scans = d["sart_full"], d["sart_full_repeat"], d["noise_free"]
        bias.append({"phantom": row["phantom"], **{k: noise.bias_fraction(*scans, region) for k, region in regions.items()}})
        for roi_id, roi in rois[(rois["phantom"] == row["phantom"]) & rois["accepted"]].iterrows():
            key = {"roi_id": roi_id, "phantom": row["phantom"], "population": roi["population"]}
            patches.append((key, crop(d["sart_full"], roi)))
    upper = float(np.median(p995))
    bias = pd.DataFrame(bias)
    bias.to_csv(results_folder(args, "noise_models") / "bias_fraction.csv", index=False)
    for region in ("interior", "edge"):
        print(f"bias fraction of r - r0, {region}: {bias[region].min():.1%} to {bias[region].max():.1%}")
    features = pd.DataFrame([{**key, **extract(patch, upper, 32)} for key, patch in patches])
    eligible = eligible_features(features)
    eligible.to_csv(results_folder(args, "noise_models") / "feature_eligibility.csv", index=False)
    print(f"eligible features: {int(eligible['eligible'].sum())} of {len(eligible)}")

    initial, initial_phantoms = variance_scale(root, calibration)
    calibrated, _ = variance_scale(root, calibration, models["calibrated"]["excluded_views"], use_footprint=True)
    result = {
        "feature_window_upper_per_mm": upper,
        "initial_scale": initial,
        "initial_phantoms": initial_phantoms,
        "calibrated_scale": calibrated,
    }
    (args.work / "calibration.json").write_text(json.dumps(result, indent=1))
    print(f"feature window upper bound: {upper:.8f}, frozen {settings['feature_window_upper_per_mm']:.8f}")
    for name, scale in (("initial", initial), ("calibrated", calibrated)):
        a, b = models[name]["scale"]
        print(f"{name}: s(p) = {scale[0]:.4f} + {scale[1]:.4f} p, frozen {a:.4f} + {b:.4f} p")


if __name__ == "__main__":
    main()
