"""Step 6: simulate reference-like noise for the 24 evaluation phantoms, validate it and crop the ROIs.

The calibrated model needs the ASTRA toolbox and an NVIDIA GPU; the other two use TorchTomo. Before the calibrated model
is used, its reconstructor must reproduce the stored full-dose and noise-free images of one calibration phantom.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import parser, results_folder
from nmccc import noise
from nmccc.data import benchmark_path, benchmark_phantoms, config_json, load, scored_rois
from nmccc.names import NOISE_MODELS
from nmccc.noise_models import KEYS, full_dose_reconstructor, simulate
from nmccc.recon_astra import difference_over_noise
from nmccc.recon_torchtomo import breast_interior
from nmccc.rois import crop_all

CHECK_PHANTOM, CHECK_LIMIT = "310045", 0.10  # RMS difference relative to the RMS noise


def check_reconstructor(args: argparse.Namespace, margin: int) -> None:
    """Stop if the ASTRA reconstructor does not reproduce the stored images of one calibration phantom."""
    phantoms = benchmark_phantoms("calibration").set_index("phantom", drop=False)
    d = load(benchmark_path(args.benchmark_set, phantoms.loc[CHECK_PHANTOM]), *KEYS, "proj_noise_free", "noise_free")
    reconstruct, interior = full_dose_reconstructor(d), breast_interior(d["breast_mask"], margin)
    reference_noise = d["sart_full"].astype(np.float64) - d["noise_free"].astype(np.float64)
    rows = []
    for image, projections in (("sart_full", "proj_full"), ("noise_free", "proj_noise_free")):
        ratio = difference_over_noise(reconstruct(d[projections]), d[image], reference_noise, interior)
        rows.append({"phantom": CHECK_PHANTOM, "image": image, "difference_over_noise": ratio})
        print(f"{CHECK_PHANTOM} {image}: RMS difference {ratio:.3%} of the noise RMS", flush=True)
    pd.DataFrame(rows).to_csv(results_folder(args, "noise_models") / "reconstructor_check.csv", index=False)
    if max(r["difference_over_noise"] for r in rows) >= CHECK_LIMIT:
        raise RuntimeError("the reconstructor does not reproduce the stored images")


def main() -> None:
    """Run this step."""
    p = parser(__doc__, "benchmark")
    p.add_argument("--models", nargs="+", choices=NOISE_MODELS, default=list(NOISE_MODELS))
    args = p.parse_args()
    settings, rows = config_json("settings.json"), []
    (args.work / "crops").mkdir(parents=True, exist_ok=True)
    if "calibrated" in args.models:
        check_reconstructor(args, settings["interior_margin_pixels"])
    for _, row in benchmark_phantoms("evaluation").iterrows():
        phantom, data = row["phantom"], None
        rois = scored_rois(phantom)
        for model in args.models:
            out = args.work / "crops" / f"{phantom}_noise_{model}.npz"
            if not out.exists():
                data = data or load(benchmark_path(args.benchmark_set, row), *KEYS, "noise_free")
                base, simulated = simulate(model, phantom, data, draws=settings["draws"], backend=args.backend)
                interior = breast_interior(data["breast_mask"], settings["interior_margin_pixels"])
                reference = data["sart_full"].astype(np.float64) - data["noise_free"].astype(np.float64)
                check = {
                    "model": model,
                    "phantom": phantom,
                    "quartile": row["quartile"],
                    **noise.validate(reference, simulated, interior, noise.interior_tiles(interior)),
                    "reconstruction_difference_over_noise": difference_over_noise(
                        base, data["sart_full"], reference, interior
                    ),
                }
                crops = np.stack([crop_all(s, rois) for s in simulated])
                np.savez(out, roi_ids=rois["roi_id"].to_numpy(str), noise=crops, validation=json.dumps(check))
            with np.load(out) as d:
                rows.append(json.loads(str(d["validation"])))
            print(f"{phantom} {model}: variance ratio {rows[-1]['variance_ratio']:.3f}", flush=True)
    table = pd.DataFrame(rows)
    folder = results_folder(args, "noise_models")
    table.to_csv(folder / "validation_per_phantom.csv", index=False)
    means = table.groupby(["model", "quartile"])[[*noise.RATIOS, "variance_map_corr"]].mean().reset_index()
    means["meets_criterion"] = [noise.meets_criterion(r) for _, r in means.iterrows()]
    means.to_csv(folder / "validation_by_quartile.csv", index=False)
    print(means.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
