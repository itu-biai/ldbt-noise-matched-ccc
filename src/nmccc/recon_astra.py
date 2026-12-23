"""Full-dose reconstruction operator R: the OS-SART used for the datasets' reference images, in ASTRA.

ASTRA SIRT3D_CUDA with one iteration per subset, 5 interleaved subsets, 10 sweeps, zero start, nonnegativity and
the valid-pixel mask. The volume is extended by 8 slices above and below during the iterations and cropped after.
Needs an NVIDIA GPU.

Layouts: ASTRA volumes are (slice, column, row) and ASTRA projections (detector row, view, detector column); dataset
arrays are (slice, row, column) and (view, detector row, detector column).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

SWEEPS, SUBSETS, MARGIN = 10, 5, 8
PIXEL_MM, SLICE_MM = 0.34, 1.0


class FullDoseReconstructor:
    """Prepared once per phantom; call it with log projections (view, row, column)."""

    def __init__(
        self, geometry_vectors: ArrayLike, volume_box_mm: ArrayLike, shape: tuple[int, int, int], valid: ArrayLike
    ) -> None:
        import astra

        self.astra, self.shape = astra, tuple(int(s) for s in shape)
        slices, rows, columns = self.shape
        x0, x1, y0, y1, z0, z1 = map(float, volume_box_mm)
        spacing = ((x1 - x0) / rows, (y1 - y0) / columns, (z1 - z0) / slices)
        if not np.allclose(spacing, (PIXEL_MM, PIXEL_MM, SLICE_MM), atol=1e-3, rtol=0):
            raise ValueError(f"volume_box_mm does not match the grid {self.shape}: spacing {spacing}")
        margin_mm = MARGIN * SLICE_MM
        self.volume_geometry = astra.create_vol_geom(
            columns, rows, slices + 2 * MARGIN, x0, x1, y0, y1, z0 - margin_mm, z1 + margin_mm
        )
        self.valid = np.asarray(valid, bool)
        views, detector_rows, detector_columns = self.valid.shape
        vectors = np.asarray(geometry_vectors, np.float64)
        if vectors.shape != (views, 12):
            raise ValueError(f"geometry_vectors {vectors.shape} do not match {views} views")
        self.subsets = [np.arange(k, views, SUBSETS) for k in range(SUBSETS)]
        self.geometries = [
            astra.create_proj_geom("cone_vec", detector_rows, detector_columns, vectors[i]) for i in self.subsets
        ]
        self.masks = [np.ascontiguousarray(self.valid[i].transpose(1, 0, 2).astype(np.float32)) for i in self.subsets]

    def __call__(self, projections: ArrayLike) -> np.ndarray:
        """Reconstruct log projections on the dataset grid, in mm^-1."""
        astra = self.astra
        p = np.asarray(projections, np.float32)
        if p.shape != self.valid.shape:
            raise ValueError(f"projections {p.shape} do not match the mask {self.valid.shape}")
        volume_id = astra.data3d.create("-vol", self.volume_geometry, 0.0)
        data, algorithms = [volume_id], []
        try:
            for index, geometry, mask in zip(self.subsets, self.geometries, self.masks):
                sinogram_id = astra.data3d.create("-sino", geometry, np.ascontiguousarray(p[index].transpose(1, 0, 2)))
                mask_id = astra.data3d.create("-sino", geometry, mask)
                data += [sinogram_id, mask_id]
                config = astra.astra_dict("SIRT3D_CUDA")
                config["ReconstructionDataId"] = volume_id
                config["ProjectionDataId"] = sinogram_id
                config["option"] = {"MinConstraint": 0.0, "SinogramMaskId": mask_id}
                algorithms.append(astra.algorithm.create(config))
            for _ in range(SWEEPS):
                for algorithm in algorithms:
                    astra.algorithm.run(algorithm, 1)
            volume = astra.data3d.get(volume_id)
        finally:
            for algorithm in algorithms:
                astra.algorithm.delete(algorithm)
            astra.data3d.delete(data)
        out = np.ascontiguousarray(volume[MARGIN : MARGIN + self.shape[0]].transpose(0, 2, 1), dtype=np.float32)
        if out.shape != self.shape or not np.isfinite(out).all():
            raise RuntimeError("the reconstruction has a wrong shape or nonfinite values")
        return out


def difference_over_noise(candidate: ArrayLike, reference: ArrayLike, noise: ArrayLike, interior: np.ndarray) -> float:
    """RMS(candidate - reference) / RMS(noise) inside the breast interior."""
    c, r, n = (np.asarray(x, np.float64)[interior] for x in (candidate, reference, noise))
    return float(np.sqrt(np.mean((c - r) ** 2)) / np.sqrt(np.mean(n**2)))
