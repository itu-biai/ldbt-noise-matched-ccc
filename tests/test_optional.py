"""Checks that need the optional packages (PyRadiomics, PyTorch); skipped without them."""

from __future__ import annotations

import numpy as np
import pytest

from nmccc.names import PANEL


def test_fixed_bin_origin() -> None:
    """A shift by whole gray levels leaves the co-occurrence contrast unchanged."""
    pytest.importorskip("radiomics")
    from nmccc.features import extract

    patch = np.random.default_rng(0).uniform(0.02, 0.03, (32, 32))
    shifted = extract(patch + 0.04 / 32 * 8, 0.04)
    values = extract(patch, 0.04)
    assert set(values) == set(PANEL) and np.isfinite(list(values.values())).all()
    # moving every pixel by eight gray levels leaves the co-occurrence contrast unchanged
    assert np.isclose(values["glcm_Contrast"], shifted["glcm_Contrast"])


def test_softglcm_and_unet() -> None:
    """The loss is zero for equal images and the network keeps the slice shape."""
    torch = pytest.importorskip("torch")
    from nmccc.unet import SoftGLCMLoss, UNet, predict_slices

    x = torch.rand(2, 1, 32, 32)
    assert SoftGLCMLoss()(x, x).item() == 0
    assert SoftGLCMLoss()(x, x * 0.5).item() > 0
    slices = np.random.default_rng(0).uniform(0, 0.05, (2, 40, 50)).astype(np.float32)
    assert predict_slices(UNet(), slices, 0.06).shape == slices.shape
