"""Agreement of candidate rankings with the noise-free benchmark ranking."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import kendalltau

from nmccc.concordance import Scores, paired_bootstrap
from nmccc.names import PANEL


def tau_b(a: ArrayLike, b: ArrayLike) -> float:
    """Kendall's tau_b, NaN if a score is undefined."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    return float(kendalltau(a, b, variant="b").statistic)


def interval(samples: ArrayLike) -> tuple[float, float]:
    """95% percentile interval over the defined resamples."""
    samples = np.asarray(samples, float)
    samples = samples[np.isfinite(samples)]
    if not len(samples):
        return float("nan"), float("nan")
    low, high = np.quantile(samples, (0.025, 0.975))
    return float(low), float(high)


def noise_matched_features(features: pd.DataFrame, draws: int) -> pd.DataFrame:
    """Average each feature over the first `draws` realizations of every ROI and candidate.

    `features` needs the columns roi_id, phantom, population, levels, candidate, draw and the 12 features.
    A cell with an undefined value in any realization stays undefined.
    """
    keys = ["roi_id", "phantom", "population", "levels", "candidate"]
    grouped = features[features["draw"] < draws].groupby(keys)[list(PANEL)]
    mean, finite = grouped.mean(), grouped.count()
    return mean.where(finite == draws).reset_index()


def matched_arrays(
    features: pd.DataFrame, population: str, levels: int, images: list[str]
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Feature arrays (image, ROI, feature) on the ROIs available for every image, and the phantom of each ROI."""
    rows = features[(features["population"] == population) & (features["levels"] == levels)]
    tables = {img: t.set_index("roi_id") for img, t in rows[rows["image"].isin(images)].groupby("image")}
    missing = [img for img in images if img not in tables]
    if missing:
        raise KeyError(f"no features for {missing[:3]} ({population}, {levels} levels)")
    ids = sorted(set.intersection(*(set(t.index) for t in tables.values())))
    arrays = np.stack([tables[img].loc[ids, list(PANEL)].to_numpy(float) for img in images])
    return ids, arrays, tables[images[0]].loc[ids, "phantom"].astype(str).to_numpy()


def score_rankings(
    features: pd.DataFrame,
    population: str,
    levels: int,
    specs: dict[str, tuple[str, list[str]]],
    *,
    resamples: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Scores], int, int]:
    """Score the candidates under several rules on one ROI set with the same bootstrap draws.

    specs maps a rule name to (reference image, [candidate images]); all lists use the same candidate order.
    Returns {rule: Scores}, the number of ROIs and the number of phantoms.
    """
    images = list(dict.fromkeys(img for ref, cands in specs.values() for img in (ref, *cands)))
    ids, arrays, phantoms = matched_arrays(features, population, levels, images)
    index = {img: i for i, img in enumerate(images)}
    scores = {
        name: paired_bootstrap(
            arrays[index[ref]], arrays[[index[c] for c in cands]], phantoms, resamples=resamples, seed=seed
        )
        for name, (ref, cands) in specs.items()
    }
    return scores, len(ids), len(set(phantoms))


def _reduce(scores: Scores, reduce: Callable[[np.ndarray], np.ndarray] | None) -> tuple[np.ndarray, np.ndarray]:
    if reduce is None:
        return scores.macro, scores.macro_samples
    return reduce(scores.features), reduce(scores.feature_samples)


def compare_agreement(
    scores: dict[str, Scores],
    a: str,
    b: str,
    benchmark: str = "benchmark",
    reduce: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict:
    """tau_b(a, benchmark) - tau_b(b, benchmark) with a paired 95% interval.

    `reduce` turns (..., feature) CCCs into one score per candidate; the default is the macro CCC.
    """
    (tp, ts), (pa, sa), (pb, sb) = (_reduce(scores[k], reduce) for k in (benchmark, a, b))
    difference = np.array([tau_b(x, t) - tau_b(y, t) for x, y, t in zip(sa, sb, ts)])
    low, high = interval(difference)
    tau_x, tau_y = tau_b(pa, tp), tau_b(pb, tp)
    return {"tau_a": tau_x, "tau_b": tau_y, "difference": tau_x - tau_y, "ci_low": low, "ci_high": high}


def contrast(scores: Scores, a: list[int], b: list[int]) -> dict:
    """Difference of the mean macro CCC of two groups of candidates with a paired 95% interval."""
    point, samples = scores.macro, scores.macro_samples
    low, high = interval(samples[:, a].mean(1) - samples[:, b].mean(1))
    return {"difference": float(point[a].mean() - point[b].mean()), "ci_low": low, "ci_high": high}


def eligible_features(features: pd.DataFrame) -> pd.DataFrame:
    """Eligibility on the full-dose calibration ROIs: at least 95% finite values, from at least two phantoms,
    with a range above 1e-12."""
    rows = []
    for population, group in features.groupby("population"):
        for name in PANEL:
            values = group[name].to_numpy(float)
            finite = np.isfinite(values)
            spread = float(np.ptp(values[finite])) if finite.any() else 0.0
            phantoms = int(group.loc[finite, "phantom"].nunique())
            rows.append(
                {
                    "population": population,
                    "feature": name,
                    "finite_fraction": float(finite.mean()),
                    "phantoms": phantoms,
                    "range": spread,
                    "eligible": bool(finite.mean() >= 0.95 and phantoms >= 2 and spread > 1e-12),
                }
            )
    return pd.DataFrame(rows)
