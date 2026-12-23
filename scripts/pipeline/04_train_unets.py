"""Step 4: train the six U-Net checkpoints (L1 and L1 + SoftGLCM, three seeds each) on the training set.

Inputs are 25%-dose reconstructions, targets the noisy full-dose reconstructions. The gradient check that fixed the
SoftGLCM weight is repeated before training; the runs use the frozen weight. Needs a GPU.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from common import parser, results_folder
from nmccc.data import config_json, load, training_path, training_phantoms
from nmccc.names import SEEDS
from nmccc.recon_torchtomo import ReconConfig, os_sart
from nmccc.training import (
    MAX_UPDATES,
    TEXTURE_WEIGHT,
    cut_patches,
    sample_patches,
    texture_gradient_ratios,
    texture_weight_from_ratios,
    train_run,
)

PATCHES = {"training": 128, "tuning": 32}  # per phantom


def paired_patches(args: argparse.Namespace, role: str, upper: float) -> tuple[np.ndarray, np.ndarray]:
    """Input and target patches of all phantoms with this role, cached per phantom."""
    folder = args.work / "patches"
    folder.mkdir(parents=True, exist_ok=True)
    inputs, targets = [], []
    for _, row in training_phantoms(role).iterrows():
        cache = folder / f"{row['phantom']}.npz"
        if not cache.exists():
            d = load(
                training_path(args.training_set, row), "proj_25", "proj_valid", "sart_full", "breast_mask", "volume_box_mm"
            )
            target = d["sart_full"].astype(np.float32)
            low = os_sart(d["proj_25"], d["proj_valid"], d["volume_box_mm"], target.shape, ReconConfig(backend=args.backend))
            places = sample_patches(d["breast_mask"], PATCHES[role], seed=int(row["phantom"]) + 42)
            np.savez_compressed(cache, x=cut_patches(low, places, upper), y=cut_patches(target, places, upper))
            print(f"{role} {row['phantom']}", flush=True)
        with np.load(cache) as d:
            inputs.append(d["x"])
            targets.append(d["y"])
    return np.concatenate(inputs), np.concatenate(targets)


def main() -> None:
    """Run this step."""
    p = parser(__doc__, "training")
    p.add_argument("--updates", type=int, default=MAX_UPDATES)
    args = p.parse_args()
    upper = config_json("settings.json")["unet_input_upper_per_mm"]
    train, tuning = (paired_patches(args, role, upper) for role in PATCHES)
    out, summaries = args.work / "checkpoints", []
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if args.backend == "cuda" else "cpu"
    check = pd.DataFrame(texture_gradient_ratios(train, SEEDS, device=device))
    check.to_csv(results_folder(args, "unet_training") / "texture_weight_check.csv", index=False)
    print(
        f"SoftGLCM weight: {texture_weight_from_ratios(check['softglcm_over_l1']):g}, frozen {TEXTURE_WEIGHT:g}", flush=True
    )
    for seed in SEEDS:
        for objective, weight in (("l1", 0.0), ("l1_softglcm", TEXTURE_WEIGHT)):
            state, summary = train_run(
                train, tuning, seed=seed, texture_weight=weight, device=device, max_updates=args.updates
            )
            torch.save(state, out / f"unet_{objective}_seed{seed}.pt")
            summaries.append({"objective": objective, **summary})
            print(summaries[-1], flush=True)
    pd.DataFrame(summaries).to_csv(results_folder(args, "unet_training") / "runs.csv", index=False)


if __name__ == "__main__":
    main()
