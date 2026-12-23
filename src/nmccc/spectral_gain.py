"""Spectrally adjusted noise model: OS-SART setting and in-plane radial gain fitted on calibration phantoms."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from nmccc.noise import RATIOS, meets_criterion, radial_frequency

GRID = [(sweeps, subsets) for subsets in (5, 25) for sweeps in (10, 15, 20, 30, 40)]
EDGES = np.linspace(0.0, np.sqrt(0.5), 19)  # radial frequency bins in cycles per pixel, up to the corner


def radial_profile(spectrum: np.ndarray) -> np.ndarray:
    """Mean of a 2D spectrum in radial frequency bins."""
    index = np.clip(np.digitize(radial_frequency(spectrum.shape), EDGES) - 1, 0, len(EDGES) - 2)
    return np.array([spectrum[index == i].mean() if (index == i).any() else np.nan for i in range(len(EDGES) - 1)])


def fit_gain(reference_profile: ArrayLike, simulated_profile: ArrayLike) -> np.ndarray:
    """Amplitude gain sqrt(reference / simulated) per radial bin, limited to 0.5-2."""
    gain = np.sqrt(np.asarray(reference_profile, float) / np.asarray(simulated_profile, float))
    return np.clip(np.where(np.isfinite(gain), gain, 1.0), 0.5, 2.0)


def apply_gain(volume: ArrayLike, gain: ArrayLike) -> np.ndarray:
    """Filter every slice with the radial gain, linear between bin centres."""
    volume = np.asarray(volume, np.float64)
    centres = 0.5 * (EDGES[:-1] + EDGES[1:])
    gain_2d = np.interp(radial_frequency(volume.shape[1:]), centres, gain)
    return np.real(np.fft.ifft2(np.fft.fft2(volume, axes=(1, 2)) * gain_2d, axes=(1, 2))).astype(np.float32)


def select_setting(rows: list[dict]) -> dict:
    """Setting with the smallest worst-case |log ratio| over variance and the bands; ties go to fewer updates."""
    mean = pd.DataFrame(rows).groupby(["sweeps", "subsets"])[list(RATIOS)].mean().reset_index()
    mean["score"] = np.abs(np.log(mean[list(RATIOS)])).max(axis=1)
    mean["updates"] = mean["sweeps"] * mean["subsets"]
    best = mean.sort_values(["score", "updates"]).iloc[0]
    return {
        "sweeps": int(best["sweeps"]),
        "subsets": int(best["subsets"]),
        "score": float(best["score"]),
        "meets_criterion": meets_criterion(best),
    }
