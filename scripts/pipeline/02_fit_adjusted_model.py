"""Step 2 (optional): choose the OS-SART setting and radial gain of the spectrally adjusted noise model.

Uses six calibration phantoms. The frozen result is in configs/noise_models.json. Needs a GPU.
"""

from __future__ import annotations

import json

import numpy as np

from common import parser
from nmccc import noise, spectral_gain
from nmccc.data import config_json, load
from nmccc.recon_torchtomo import ReconConfig, breast_interior, os_sart

KEYS = ("proj_full", "proj_noise_free", "proj_valid", "sart_full", "noise_free", "breast_mask", "volume_box_mm")


def main() -> None:
    """Run this step."""
    args = parser(__doc__, "benchmark").parse_args()
    margin = config_json("settings.json")["interior_margin_pixels"]
    rows, reference_profiles, profiles = [], [], {setting: [] for setting in spectral_gain.GRID}
    for phantom in config_json("noise_models.json")["adjusted"]["calibration_phantoms"]:
        d = load(args.benchmark_set / "calibration" / f"{phantom}.npz", *KEYS)
        interior = breast_interior(d["breast_mask"], margin)
        tiles = noise.interior_tiles(interior)
        reference = d["sart_full"].astype(np.float64) - d["noise_free"].astype(np.float64)
        reference_profiles.append(spectral_gain.radial_profile(noise.power_spectrum(reference, tiles)))
        for sweeps, subsets in spectral_gain.GRID:
            config = ReconConfig(sweeps=sweeps, subsets=subsets, backend=args.backend)
            full, free = (
                os_sart(d[k], d["proj_valid"], d["volume_box_mm"], reference.shape, config).astype(np.float64)
                for k in ("proj_full", "proj_noise_free")
            )
            ratios = noise.validate(reference, [full - free], interior, tiles)
            rows.append({"phantom": phantom, "sweeps": sweeps, "subsets": subsets, **ratios})
            spectrum = noise.power_spectrum(full - free, tiles)
            profiles[sweeps, subsets].append(spectral_gain.radial_profile(spectrum))
        print(phantom, "done", flush=True)
    setting = spectral_gain.select_setting(rows)
    simulated = np.nanmean(profiles[setting["sweeps"], setting["subsets"]], axis=0)
    setting["radial_gain"] = spectral_gain.fit_gain(np.nanmean(reference_profiles, axis=0), simulated).tolist()
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "adjusted_model.json").write_text(json.dumps(setting, indent=1))
    print(json.dumps(setting, indent=1))


if __name__ == "__main__":
    main()
