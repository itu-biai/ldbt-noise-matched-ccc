"""Full-dose noise model in the projection domain, and its validation in the image domain.

A log projection p has expected counts N = N0 exp(-p). One realization perturbs the counts with Gaussian noise of
variance (N + sigma_e^2) s(p), s(p) = max(0.05, a + b p), and converts them back to a log projection, p + delta.
With the full-dose reconstruction operator R, the image-domain noise is R(p + delta) - R(p).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage

BANDS = {"low": (0.0, 1 / 6), "mid": (1 / 6, 1 / 3), "high": (1 / 3, np.inf)}  # cycles per pixel
RATIOS = ("variance_ratio", "low_band_ratio", "mid_band_ratio", "high_band_ratio")
TILE = 64


def rng_for(tag: str) -> np.random.Generator:
    """Generator seeded from a text tag, so each phantom and noise model has its own reproducible stream."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "big"))


def footprint(valid: ArrayLike, *projections: ArrayLike) -> np.ndarray:
    """Valid detector pixels inside the breast footprint of every scan (p > 0; the datasets store 0 outside)."""
    mask = np.asarray(valid, bool).copy()
    for p in projections:
        mask &= np.asarray(p) > 0
    return mask


def scan_difference_noise(p1: ArrayLike, p2: ArrayLike) -> np.ndarray:
    """Noise of one scan from two scans of the same phantom: (p1 - p2) / sqrt(2)."""
    return (np.asarray(p1, np.float64) - np.asarray(p2, np.float64)) / np.sqrt(2.0)


def bias_fraction(full_dose: ArrayLike, full_dose_repeat: ArrayLike, noise_free: ArrayLike, region: np.ndarray) -> float:
    """Share of the residual r - r0 that is not noise: the correlation of the residuals of two independent scans."""
    first, second = (np.asarray(r)[region].astype(np.float64) for r in (full_dose, full_dose_repeat))
    truth = np.asarray(noise_free)[region].astype(np.float64)
    return float(np.corrcoef(first - truth, second - truth)[0, 1])


def model_variance(p: ArrayLike, n0: float, sigma_e: float) -> np.ndarray:
    """Variance of a log projection for quantum plus electronic noise, before the scale s(p)."""
    counts = n0 * np.exp(-np.asarray(p, dtype=np.float64))
    return (counts + sigma_e**2) / counts**2


def fit_variance_scale(p: ArrayLike, noise: ArrayLike, model: ArrayLike, bins: int = 10) -> tuple[float, float]:
    """Least-squares fit of s(p) = a + b p to measured / modelled variance in equal-count bins of p."""
    p, noise, model = (np.asarray(x, np.float64) for x in (p, noise, model))
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    centres, ratios = [], []
    for low, high in pairwise(edges):
        s = (p >= low) & (p <= high)
        centres.append(float(np.median(p[s])))
        ratios.append(float(noise[s].var() / model[s].mean()))
    b, a = np.polyfit(centres, ratios, 1)
    return float(a), float(b)


def draw_delta(
    p: ArrayLike, mask: np.ndarray, n0: float, sigma_e: float, rng: np.random.Generator, scale: tuple[float, float]
) -> np.ndarray:
    """One log-projection perturbation delta (view, row, column); zero outside the mask."""
    p = np.asarray(p, np.float64)
    counts = n0 * np.exp(-p)
    variance = (counts + sigma_e**2) * np.clip(scale[0] + scale[1] * p, 0.05, None)
    noisy = np.maximum(counts + np.sqrt(variance) * rng.standard_normal(p.shape), 1.0)
    return np.where(mask, -np.log(noisy / n0) - p, 0.0).astype(np.float32)


def simulate(
    reconstruct: Callable[[np.ndarray], np.ndarray],
    p: np.ndarray,
    mask: np.ndarray,
    n0: float,
    sigma_e: float,
    rng: np.random.Generator,
    scale: tuple[float, float],
    draws: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """R(p) and `draws` image-domain noise realizations R(p + delta_k) - R(p)."""
    base = reconstruct(p)
    return base, [reconstruct(p + draw_delta(p, mask, n0, sigma_e, rng, scale)) - base for _ in range(draws)]


# --- validation against the reference noise n = r - r0 -------------------------------------------------------------


def interior_tiles(interior: np.ndarray, size: int = TILE) -> list[tuple[int, int, int]]:
    """Non-overlapping in-plane tiles that lie completely inside the breast interior."""
    slices, rows, columns = interior.shape
    return [
        (z, top, left)
        for z in range(slices)
        for top in range(0, rows - size + 1, size)
        for left in range(0, columns - size + 1, size)
        if interior[z, top : top + size, left : left + size].all()
    ]


def radial_frequency(shape: tuple[int, int]) -> np.ndarray:
    """Radial spatial frequency of a 2D FFT grid in cycles per pixel."""
    fy, fx = np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :]
    return np.sqrt(fy**2 + fx**2)


def power_spectrum(noise: ArrayLike, tiles: list[tuple[int, int, int]], size: int = TILE) -> np.ndarray:
    """Mean Hann-windowed periodogram over the tiles."""
    window = np.outer(np.hanning(size), np.hanning(size))
    total = np.zeros((size, size))
    for z, top, left in tiles:
        x = np.asarray(noise[z, top : top + size, left : left + size], np.float64)
        total += np.abs(np.fft.fft2((x - x.mean()) * window)) ** 2 / (window**2).sum()
    return total / max(len(tiles), 1)


def band_powers(spectrum: np.ndarray) -> dict[str, float]:
    """Power in the low, middle and high frequency bands."""
    f = radial_frequency(spectrum.shape)
    return {name: float(spectrum[(f >= low) & (f < high)].sum()) for name, (low, high) in BANDS.items()}


def local_variance(x: ArrayLike, window: int = 15) -> np.ndarray:
    """Variance in a moving in-plane window."""
    x = np.asarray(x, np.float64)
    mean = ndimage.uniform_filter(x, (1, window, window))
    return ndimage.uniform_filter(x * x, (1, window, window)) - mean * mean


def validate(
    true_noise: ArrayLike,
    simulated: list[np.ndarray],
    interior: np.ndarray,
    tiles: list[tuple[int, int, int]],
    size: int = TILE,
) -> dict:
    """Simulated / reference ratios of variance and band power, and the correlation of the variance maps."""
    true_noise = np.asarray(true_noise, np.float64)
    out = {
        "variance_ratio": float(
            np.mean([s[interior].astype(np.float64).var() for s in simulated]) / true_noise[interior].var()
        )
    }
    if not tiles:  # breast too small for one interior tile
        return {**out, **{f"{k}_band_ratio": np.nan for k in BANDS}, "variance_map_corr": np.nan, "tiles": 0}
    reference = band_powers(power_spectrum(true_noise, tiles, size))
    bands = [band_powers(power_spectrum(s, tiles, size)) for s in simulated]
    core = ndimage.binary_erosion(interior, structure=np.ones((1, 15, 15), bool))
    simulated_map = np.mean([local_variance(s)[core] for s in simulated], axis=0)
    return {
        **out,
        **{f"{k}_band_ratio": float(np.mean([b[k] for b in bands])) / reference[k] for k in BANDS},
        "variance_map_corr": float(np.corrcoef(local_variance(true_noise)[core], simulated_map)[0, 1]),
        "tiles": len(tiles),
    }


def meets_criterion(row: Mapping, low: float = 0.9, high: float = 1.1) -> bool:
    """Variance and all three band ratios within 0.90 to 1.10."""
    return all(low <= row[k] <= high for k in RATIOS)
