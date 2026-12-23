"""Step 5: denoise the ROI slices of the 24 evaluation phantoms with the six U-Nets and crop the ROIs."""

from __future__ import annotations

import numpy as np
import torch

from common import parser
from nmccc.data import benchmark_phantoms, config_json, scored_rois
from nmccc.names import UNETS
from nmccc.rois import crop_all
from nmccc.unet import UNet, predict_slices


def main() -> None:
    """Run this step."""
    p = parser(__doc__)
    p.add_argument("--checkpoints", type=str, default=None, help="default: <work>/checkpoints")
    args = p.parse_args()
    upper, device = config_json("settings.json")["unet_input_upper_per_mm"], "cuda" if args.backend == "cuda" else "cpu"
    folder = args.work / "checkpoints" if args.checkpoints is None else args.checkpoints
    models = {}
    for name in UNETS:
        models[name] = UNet().to(device)
        models[name].load_state_dict(torch.load(f"{folder}/{name}.pt", map_location=device, weights_only=True))
    for phantom in benchmark_phantoms("evaluation")["phantom"]:
        rois = scored_rois(phantom)
        with np.load(args.work / "volumes" / f"{phantom}_unfiltered.npz") as d:
            volume = d["volume"]
        slices = sorted(set(rois["z"]))
        local = rois.assign(z=rois["z"].map({z: i for i, z in enumerate(slices)}))
        crops = {name: crop_all(predict_slices(model, volume[slices], upper), local) for name, model in models.items()}
        np.savez(args.work / "crops" / f"{phantom}_unets.npz", roi_ids=rois["roi_id"].to_numpy(str), **crops)
        print(phantom, flush=True)


if __name__ == "__main__":
    main()
