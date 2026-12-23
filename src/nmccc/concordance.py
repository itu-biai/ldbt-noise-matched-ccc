"""Phantom-balanced Lin's CCC, the family-balanced macro CCC and a paired phantom bootstrap."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from nmccc.names import FAMILIES


def phantom_weights(phantoms: ArrayLike) -> np.ndarray:
    """ROI weights that give every phantom the same total weight."""
    phantoms = np.asarray(phantoms)
    if phantoms.ndim != 1 or not len(phantoms):
        raise ValueError("expected a nonempty 1D array of phantom labels")
    unique, inverse, counts = np.unique(phantoms, return_inverse=True, return_counts=True)
    return 1.0 / (len(unique) * counts[inverse])


def feature_cccs(reference: ArrayLike, candidates: ArrayLike, phantoms: ArrayLike) -> np.ndarray:
    """Weighted CCC per candidate and feature.

    reference (ROI, feature), candidates (candidate, ROI, feature), phantoms (ROI,) -> (candidate, feature).
    A nonfinite value or a constant reference feature gives NaN; nothing is dropped silently.
    """
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(candidates, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 3 or b.shape[1:] != a.shape or len(phantoms) != len(a):
        raise ValueError("expected matched (ROI, feature) and (candidate, ROI, feature) arrays")
    w = phantom_weights(phantoms)
    w = w / w.sum()
    ma, mb = w @ a, np.einsum("r,crf->cf", w, b)
    da, db = a - ma, b - mb[:, None]
    va, vb = w @ da**2, np.einsum("r,crf->cf", w, db**2)
    cov = np.einsum("r,rf,crf->cf", w, da, db)
    constant = (np.ptp(a, axis=0) == 0) | (va <= 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ccc = 2 * cov / (va + vb + (ma - mb) ** 2)
    ccc[:, constant] = np.nan
    return ccc


def macro_ccc(coefficients: ArrayLike, families: Sequence[str] = FAMILIES) -> np.ndarray:
    """Mean within each feature family, then the mean of the family means."""
    values, families = np.asarray(coefficients, dtype=np.float64), np.asarray(families)
    if values.shape[-1] != len(families):
        raise ValueError("one family label per feature is required")
    names = list(dict.fromkeys(families.tolist()))
    return np.mean([values[..., families == name].mean(-1) for name in names], axis=0)


@dataclass
class Scores:
    """Point estimate and bootstrap samples of the feature-wise CCCs."""

    features: np.ndarray  # (candidate, feature)
    feature_samples: np.ndarray  # (resample, candidate, feature)

    @property
    def macro(self) -> np.ndarray:
        """Macro CCC of each candidate."""
        return macro_ccc(self.features)

    @property
    def macro_samples(self) -> np.ndarray:
        """Macro CCC of each candidate in every resample."""
        return macro_ccc(self.feature_samples)


def paired_bootstrap(
    reference: ArrayLike, candidates: ArrayLike, phantoms: ArrayLike, *, resamples: int = 1000, seed: int = 42
) -> Scores:
    """Resample whole phantoms with all of their ROIs, together for all candidates.

    The draws depend only on the seed and the set of phantoms, so calls for different references or
    noise models on the same ROIs are paired.
    """
    a, b, groups = np.asarray(reference), np.asarray(candidates), np.asarray(phantoms)
    point = feature_cccs(a, b, groups)
    unique = np.unique(groups)
    members = [np.flatnonzero(groups == p) for p in unique]
    rng = np.random.default_rng(seed)
    samples = np.empty((resamples, *point.shape))
    for i in range(resamples):
        draws = rng.integers(0, len(unique), size=len(unique))
        rows = np.concatenate([members[d] for d in draws])
        # A phantom drawn twice counts as two phantoms.
        labels = np.repeat(np.arange(len(draws)), [len(members[d]) for d in draws])
        samples[i] = feature_cccs(a[rows], b[:, rows], labels)
    return Scores(point, samples)
