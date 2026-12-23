"""The 12-feature 2D texture panel with PyRadiomics 3.1.0 and a fixed bin origin.

PyRadiomics places the first bin edge at the minimum of each ROI. Here every image is binned on the same
edges, k * upper / levels for k = 0..levels, so equal intensities get the same gray level in every image.
The gray levels PyRadiomics uses are compared with the expected ones for every ROI.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from nmccc.names import PANEL, ROI_SIZE

if TYPE_CHECKING:
    from radiomics.featureextractor import RadiomicsFeatureExtractor


PYRADIOMICS_VERSIONS = ("3.1.0", "3.1.0a2.post8+g6a761c4")  # the v3.1.0 tag reports either string
PIXEL_MM = 0.34


def to_unit_range(patch: ArrayLike, upper: float) -> np.ndarray:
    """Map [0, upper] mm^-1 to [0, 1), clipping values outside."""
    patch = np.asarray(patch, dtype=np.float64)
    if patch.shape != (ROI_SIZE, ROI_SIZE) or not np.isfinite(patch).all():
        raise ValueError(f"expected a finite {ROI_SIZE} x {ROI_SIZE} patch")
    if not np.isfinite(upper) or upper <= 0:
        raise ValueError("the intensity window needs a positive upper bound")
    return np.clip(patch / upper, 0.0, np.nextafter(1.0, 0.0))


def gray_levels(mapped: np.ndarray, levels: int) -> np.ndarray:
    """Gray level 1..levels of intensities in [0, 1)."""
    return np.floor(mapped * levels).astype(np.int32) + 1


@contextmanager
def _fixed_bin_origin(imageoperations: ModuleType, levels: int) -> Iterator[None]:
    original = imageoperations.getBinEdges

    def edges(values: ArrayLike, **kwargs: object) -> np.ndarray:
        if kwargs.get("binCount") is not None or kwargs.get("binWidth", 1.0 / levels) != 1.0 / levels:
            raise ValueError("unexpected PyRadiomics binning settings")
        return np.arange(levels + 2, dtype=np.float64) / levels

    imageoperations.getBinEdges = edges
    try:
        yield
    finally:
        imageoperations.getBinEdges = original


def _extractor(levels: int) -> RadiomicsFeatureExtractor:
    import radiomics
    from radiomics import featureextractor

    version = str(radiomics.__version__).removeprefix("v")
    if version not in PYRADIOMICS_VERSIONS:
        raise RuntimeError(f"PyRadiomics {version}; this study used 3.1.0")
    extractor = featureextractor.RadiomicsFeatureExtractor(
        binWidth=1.0 / levels,
        distances=[1],
        symmetricalGLCM=True,
        weightingNorm=None,
        force2D=False,  # the image itself is 2D
        normalize=False,
        resampledPixelSpacing=None,
        resegmentRange=None,
        preCrop=False,
        correctMask=False,
        label=1,
        minimumROIDimensions=2,
    )
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    extractor.disableAllFeatures()
    families = defaultdict(list)
    for name in PANEL:
        family, feature = name.split("_", 1)
        families[family].append(feature)
    extractor.enableFeaturesByName(**families)
    return extractor


def extract(patch: ArrayLike, upper: float, levels: int = 32) -> dict[str, float]:
    """The 12 features of one patch; undefined values are NaN."""
    import SimpleITK as sitk
    from radiomics import imageoperations

    mapped = to_unit_range(patch, upper)
    expected = gray_levels(mapped, levels)
    mask = np.ones(mapped.shape, dtype=bool)
    image, image_mask = sitk.GetImageFromArray(mapped), sitk.GetImageFromArray(mask.astype(np.uint8))
    image.SetSpacing((PIXEL_MM, PIXEL_MM))
    image_mask.CopyInformation(image)
    extractor = _extractor(levels)
    with _fixed_bin_origin(imageoperations, levels):
        labels, _ = imageoperations.binImage(mapped.copy(), mask.nonzero(), binWidth=1.0 / levels)
        if not np.array_equal(labels[mask], expected[mask]):
            raise RuntimeError("PyRadiomics binned the patch differently than expected")
        result = extractor.execute(image, image_mask)
    values = {name: float(result.get(f"original_{name}", np.nan)) for name in PANEL}
    if np.unique(expected).size == 1:  # one gray level: PyRadiomics returns a convention, not a contrast
        values["ngtdm_Contrast"] = np.nan
    return {name: v if np.isfinite(v) else np.nan for name, v in values.items()}
