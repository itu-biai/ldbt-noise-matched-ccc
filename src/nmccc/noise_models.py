"""The three frozen noise models of the paper, ready to simulate image-domain noise for one phantom."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from nmccc import noise, spectral_gain
from nmccc.data import config_json
from nmccc.recon_torchtomo import ReconConfig, os_sart

if TYPE_CHECKING:
    from nmccc.recon_astra import FullDoseReconstructor


KEYS = (
    "proj_full",
    "proj_valid",
    "sart_full",
    "breast_mask",
    "volume_box_mm",
    "geometry_vectors",
    "photons_per_pixel",
    "electronic_sigma",
)


def full_dose_reconstructor(data: dict[str, np.ndarray]) -> FullDoseReconstructor:
    """ASTRA reconstructor for the geometry of one phantom."""
    from nmccc.recon_astra import FullDoseReconstructor

    return FullDoseReconstructor(
        data["geometry_vectors"], data["volume_box_mm"], data["sart_full"].shape, data["proj_valid"]
    )


def simulate(
    model: str, phantom: str, data: dict, *, draws: int, application: bool = False, backend: str = "cuda"
) -> tuple[np.ndarray, list[np.ndarray]]:
    """R(p) and `draws` noise volumes of one phantom. `data` holds the arrays in KEYS.

    The random stream comes from the phantom ID and a tag in configs/noise_models.json. The tags are the strings used
    in the study; they only select the stream.
    """
    spec = config_json("noise_models.json")[model]
    p, valid = data["proj_full"].astype(np.float32), data["proj_valid"].astype(bool)
    if model == "calibrated":
        mask, reconstruct = noise.footprint(valid, p), full_dose_reconstructor(data)
    else:
        mask, config = valid, ReconConfig(sweeps=spec["sweeps"], subsets=spec["subsets"], backend=backend)

        def reconstruct(projections: ArrayLike) -> np.ndarray:
            return os_sart(projections, valid, data["volume_box_mm"], data["sart_full"].shape, config)

    rng = noise.rng_for(f"42:{phantom}:{spec['rng_tag_application' if application else 'rng_tag']}")
    n0, sigma_e = float(data["photons_per_pixel"]), float(data["electronic_sigma"])
    base, simulated = noise.simulate(reconstruct, p, mask, n0, sigma_e, rng, tuple(spec["scale"]), draws)
    if model == "adjusted":
        simulated = [spectral_gain.apply_gain(s, spec["radial_gain"]) for s in simulated]
    return base, simulated
