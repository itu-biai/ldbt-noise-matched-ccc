"""CCC, bootstrap, averaging over realizations and rank agreement."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nmccc.concordance import feature_cccs, macro_ccc, paired_bootstrap
from nmccc.names import FAMILIES, PANEL
from nmccc.ranking import noise_matched_features, tau_b


def lin(x: np.ndarray, y: np.ndarray) -> float:
    """Lin's formula with population moments."""
    return 2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


def test_ccc_matches_lins_formula() -> None:
    """With one ROI per phantom the score equals Lin's formula."""
    rng = np.random.default_rng(0)
    reference = rng.normal(size=(30, 12))
    candidates = reference + rng.normal(scale=0.5, size=(3, 30, 12)) + 0.2
    ccc = feature_cccs(reference, candidates, np.arange(30))
    expected = [[lin(reference[:, f], c[:, f]) for f in range(12)] for c in candidates]
    np.testing.assert_allclose(ccc, expected, rtol=1e-12)


def test_every_phantom_has_the_same_weight() -> None:
    """Extra ROIs of one phantom do not change the score."""
    rng = np.random.default_rng(1)
    reference, candidate = rng.normal(size=(6, 12)), rng.normal(size=(1, 6, 12))
    repeated = np.r_[np.arange(6), 0, 0, 0]  # three more copies of the first phantom's ROI
    a = feature_cccs(reference, candidate, np.arange(6))
    b = feature_cccs(reference[repeated], candidate[:, repeated], repeated)
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_undefined_features_stay_undefined() -> None:
    """Constant or missing features give an undefined CCC."""
    rng = np.random.default_rng(2)
    reference, candidate = rng.normal(size=(8, 12)), rng.normal(size=(2, 8, 12))
    reference[:, 3] = 1.0  # constant reference
    candidate[1, 0, 5] = np.nan
    ccc = feature_cccs(reference, candidate, np.arange(8))
    assert np.isnan(ccc[:, 3]).all()
    assert np.isnan(ccc[1, 5]) and np.isfinite(ccc[0, 5])


def test_macro_ccc_weights_families_equally() -> None:
    """Each feature family counts once."""
    values = np.array([{"glcm": 0.0, "glrlm": 0.3, "ngtdm": 0.9}[f] for f in FAMILIES])
    assert np.isclose(macro_ccc(values), 0.4)


def test_bootstrap_is_paired_across_calls() -> None:
    """Calls on the same phantoms use the same resamples."""
    rng = np.random.default_rng(3)
    reference, candidates = rng.normal(size=(20, 12)), rng.normal(size=(4, 20, 12))
    phantoms = np.repeat(np.arange(10), 2)
    together = paired_bootstrap(reference, candidates, phantoms, resamples=20)
    alone = paired_bootstrap(reference, candidates[2:3], phantoms, resamples=20)
    np.testing.assert_allclose(together.macro_samples[:, 2], alone.macro_samples[:, 0], rtol=1e-12)


def test_noise_matched_features_average_the_first_draws() -> None:
    """Averages use the first draws and stay undefined if a draw is."""
    rows = [
        {"roi_id": "a", "phantom": "1", "population": "mass", "levels": 32, "candidate": "x", "draw": k}
        | {f: float(k) for f in PANEL}
        for k in range(4)
    ]
    table = pd.DataFrame(rows)
    assert noise_matched_features(table, 2)[PANEL[0]].item() == 0.5
    assert noise_matched_features(table, 4)[PANEL[0]].item() == 1.5
    table.loc[1, PANEL[0]] = np.nan
    assert np.isnan(noise_matched_features(table, 2)[PANEL[0]].item())


def test_tau() -> None:
    """Perfect agreement gives 1 and undefined scores give NaN."""
    assert tau_b([1, 2, 3], [2, 4, 9]) == 1.0
    assert np.isnan(tau_b([1, 2, np.nan], [1, 2, 3]))
