"""Noise model, validation and spectral gain."""

from __future__ import annotations

import numpy as np

from nmccc import noise, spectral_gain


def test_drawn_noise_has_the_model_variance() -> None:
    """Drawn noise has the variance of the noise model."""
    p, n0, sigma_e, scale = np.full((1, 400, 400), 1.5), 5e4, 50.0, (1.2, -0.25)
    delta = noise.draw_delta(p, np.ones(p.shape, bool), n0, sigma_e, np.random.default_rng(0), scale)
    expected = noise.model_variance(1.5, n0, sigma_e) * (scale[0] + scale[1] * 1.5)
    assert np.isclose(delta.var(), expected, rtol=0.02)


def test_no_noise_outside_the_mask() -> None:
    """Perturbations stay inside the mask."""
    p = np.random.default_rng(0).uniform(0.5, 2, (2, 20, 20))
    mask = np.zeros(p.shape, bool)
    mask[:, 5:10] = True
    delta = noise.draw_delta(p, mask, 5e4, 50.0, np.random.default_rng(0), (1.0, 0.0))
    assert (delta[~mask] == 0).all() and (delta[mask] != 0).all()


def test_variance_scale_is_recovered_from_two_scans() -> None:
    """The fit recovers a known variance scale."""
    rng = np.random.default_rng(1)
    p, n0, sigma_e = rng.uniform(0.2, 2.5, (4, 300, 300)), 5e4, 50.0
    mask = np.ones(p.shape, bool)
    scans = [p + noise.draw_delta(p, mask, n0, sigma_e, rng, (0.9, -0.1)) for _ in range(2)]
    measured = noise.scan_difference_noise(*scans)
    a, b = noise.fit_variance_scale(p.ravel(), measured.ravel(), noise.model_variance(p, n0, sigma_e).ravel())
    assert abs(a - 0.9) < 0.03 and abs(b + 0.1) < 0.02


def test_validation_of_matching_and_of_weak_noise() -> None:
    """Matching noise meets the criterion and weak noise does not."""
    rng = np.random.default_rng(2)
    interior = np.ones((3, 128, 128), bool)
    tiles = noise.interior_tiles(interior)
    reference = rng.normal(size=interior.shape)
    good = noise.validate(reference, [rng.normal(size=interior.shape) for _ in range(4)], interior, tiles)
    weak = noise.validate(reference, [0.8 * rng.normal(size=interior.shape) for _ in range(4)], interior, tiles)
    assert noise.meets_criterion(good) and not noise.meets_criterion(weak)


def test_flat_gain_changes_nothing() -> None:
    """A gain of one returns the input."""
    volume = np.random.default_rng(3).normal(size=(2, 40, 50)).astype(np.float32)
    np.testing.assert_allclose(spectral_gain.apply_gain(volume, np.ones(18)), volume, atol=1e-6)
