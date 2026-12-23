"""Candidate reconstruction: normalized OS-SART with TorchTomo 0.5.0, and the Gaussian baselines.

10 sweeps over 5 interleaved view subsets, zero start, nonnegativity after every update, invalid rays masked, and
8 extra slices above and below that are cropped after the iterations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter

if TYPE_CHECKING:
    import torch


VIEWS = 25
HALF_ANGLE_DEG = 25.0
PIXEL_MM, SLICE_MM = 0.34, 1.0
SOURCE_TO_DETECTOR_MM, SOURCE_TO_AXIS_MM = 650.0, 600.0
MARGIN = 8
TRUNCATE = 4.0  # Gaussian kernel radius in units of sigma
PROJECTION_SIGMA = 0.5


@dataclass(frozen=True)
class ReconConfig:
    """Settings of the TorchTomo OS-SART."""

    sweeps: int = 10
    subsets: int = 5
    weight_threshold: float = 1e-6
    backend: str = "cuda"  # "torch" runs on the CPU, slowly
    samples_per_ray: int | None = None  # default: ceil(1.3 * depth / pixel)
    ray_chunk: int = 16384


def _subsets(count: int) -> list[list[int]]:
    return [list(range(start, VIEWS, count)) for start in range(count)]


def _projector(
    volume_box_mm: ArrayLike,
    shape: tuple[int, int, int],
    views: Sequence[int],
    detector_shape: tuple[int, int],
    config: ReconConfig,
    device: torch.device,
) -> torch.nn.Module:
    import torch
    from torchtomo.dbt import BreastTomosynthesis

    slices, rows, columns = shape
    box = np.asarray(volume_box_mm, dtype=float)
    spacing = ((box[1] - box[0]) / rows, (box[3] - box[2]) / columns, (box[5] - box[4]) / slices)
    if not np.allclose(spacing, (PIXEL_MM, PIXEL_MM, SLICE_MM), atol=1e-3, rtol=0):
        raise ValueError(f"volume_box_mm does not match the grid {shape}: spacing {spacing}")
    depth = slices + 2 * MARGIN
    angles = np.linspace(-math.radians(HALF_ANGLE_DEG), math.radians(HALF_ANGLE_DEG), VIEWS)[list(views)]
    return BreastTomosynthesis(
        (depth, columns, rows),
        angles=torch.as_tensor(angles, dtype=torch.float32),
        detector_shape=tuple(detector_shape),
        pixel_size=PIXEL_MM,
        source_to_detector=SOURCE_TO_DETECTOR_MM,
        source_to_axis=SOURCE_TO_AXIS_MM,
        source_y=-detector_shape[1] * PIXEL_MM / 2,  # the source is above the chest-wall edge
        voxel_spacing=(SLICE_MM, PIXEL_MM, PIXEL_MM),
        volume_center=((box[0] + box[1]) / 2, (box[2] + box[3]) / 2, (box[4] + box[5]) / 2),
        n_samples=config.samples_per_ray or math.ceil(1.3 * depth / PIXEL_MM),
        ray_chunk=config.ray_chunk,
        backend=config.backend,
        device=device,
    )


def _check_backend(operator: torch.nn.Module, volume: torch.Tensor, config: ReconConfig) -> None:
    """TorchTomo can fall back to its slower PyTorch backend, whose results differ slightly."""
    kernels = operator.operator._use_kernels(volume)
    if kernels != (config.backend == "cuda"):
        raise RuntimeError(f"requested the {config.backend} backend, but TorchTomo would not use it")


def _crop(volume: torch.Tensor, slices: int) -> np.ndarray:
    return np.ascontiguousarray(np.swapaxes(volume[0, 0, MARGIN : MARGIN + slices].cpu().numpy(), -1, -2))


def os_sart(
    projections: ArrayLike,
    valid: ArrayLike,
    volume_box_mm: ArrayLike,
    shape: tuple[int, int, int],
    config: ReconConfig = ReconConfig(),
) -> np.ndarray:
    """Reconstruct log projections (view, row, column) on the dataset grid (slice, row, column), in mm^-1."""
    import torch

    device = torch.device("cuda" if config.backend == "cuda" else "cpu")
    valid = np.asarray(valid, dtype=bool)
    p = np.where(valid, np.asarray(projections, dtype=np.float32), 0)
    if p.shape != valid.shape or p.shape[0] != VIEWS:
        raise ValueError(f"expected {VIEWS} views that match the mask, got {p.shape} and {valid.shape}")
    measured = torch.as_tensor(p, device=device)[None, None]
    rays = torch.as_tensor(valid, device=device)[None, None]
    slices, rows, columns = shape
    with torch.no_grad():
        volume = torch.zeros((1, 1, slices + 2 * MARGIN, columns, rows), device=device)
        prepared = []
        for views in _subsets(config.subsets):
            operator = _projector(volume_box_mm, shape, views, p.shape[1:], config, device)
            _check_backend(operator, volume, config)
            subset_rays = rays[:, :, views].float()
            row_sums = operator(torch.ones_like(volume))
            column_sums = operator.adjoint(subset_rays)
            row_weight = torch.where(row_sums > config.weight_threshold, 1 / row_sums, 0) * subset_rays
            column_weight = torch.where(column_sums > config.weight_threshold, 1 / column_sums, 0)
            prepared.append((operator, measured[:, :, views], row_weight, column_weight))
        for _ in range(config.sweeps):
            for operator, data, row_weight, column_weight in prepared:
                residual = (data - operator(volume)) * row_weight
                volume = (volume + operator.adjoint(residual) * column_weight).clamp_min(0)
    out = _crop(volume, slices)
    if not np.isfinite(out).all():
        raise RuntimeError("nonfinite reconstruction")
    return out


def support(
    valid: ArrayLike, volume_box_mm: ArrayLike, shape: tuple[int, int, int], config: ReconConfig = ReconConfig()
) -> np.ndarray:
    """Voxels seen by at least one valid ray in at least one subset."""
    import torch

    device = torch.device("cuda" if config.backend == "cuda" else "cpu")
    valid = np.asarray(valid, dtype=bool)
    rays = torch.as_tensor(valid, device=device)[None, None]
    slices, rows, columns = shape
    seen = torch.zeros((1, 1, slices + 2 * MARGIN, columns, rows), dtype=torch.bool, device=device)
    with torch.no_grad():
        for views in _subsets(config.subsets):
            operator = _projector(volume_box_mm, shape, views, valid.shape[1:], config, device)
            seen |= operator.adjoint(rays[:, :, views].float()) > config.weight_threshold
    return _crop(seen, slices)


def smooth_projections(
    projections: ArrayLike, valid: ArrayLike, sigma: float = PROJECTION_SIGMA
) -> tuple[np.ndarray, np.ndarray]:
    """Mask-normalized Gaussian per view, G(M p) / G(M), and the valid mask eroded by the kernel radius."""
    p, valid = np.asarray(projections, dtype=np.float32), np.asarray(valid, dtype=bool)
    radius = int(TRUNCATE * sigma + 0.5)
    structure = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
    smoothed, kept = np.zeros_like(p), np.zeros_like(valid)
    for v in range(len(p)):
        numerator = gaussian_filter(np.where(valid[v], p[v], 0), sigma=sigma, mode="constant", radius=radius)
        weight = gaussian_filter(valid[v].astype(np.float32), sigma=sigma, mode="constant", radius=radius)
        with np.errstate(invalid="ignore", divide="ignore"):
            smoothed[v] = np.where(weight > 0, numerator / weight, 0.0)
        kept[v] = binary_erosion(valid[v], structure=structure, border_value=0)
    smoothed[~kept] = 0.0
    return smoothed, kept


def smooth_image(volume: ArrayLike, sigma: float) -> np.ndarray:
    """In-plane Gaussian; sigma 0 returns the volume unchanged."""
    volume = np.asarray(volume, dtype=np.float32)
    return volume if sigma == 0 else gaussian_filter(volume, sigma=(0, sigma, sigma), mode="reflect")


def breast_interior(mask: np.ndarray, margin: int = 15) -> np.ndarray:
    """Breast voxels more than `margin` pixels in-plane from the mask edge; the image border counts as outside."""
    mask = np.asarray(mask, dtype=bool)
    interior = np.zeros_like(mask)
    for z, plane in enumerate(mask):
        if plane.any():
            interior[z] = distance_transform_edt(np.pad(plane, 1))[1:-1, 1:-1] > margin
    return interior
