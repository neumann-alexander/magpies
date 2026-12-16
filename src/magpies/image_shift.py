"""Predict where a tilt series sits in a larger volume from its image shift."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ShiftCalibration:
    """Linear relation between image shift (µm) and x, y position (Å).

    The relation is a full 2x2 matrix because the image-shift axes are mirrored, rotated
    and not exactly perpendicular in the volume. MDOC files do not record it, so it has
    to be fitted to a few known placements.
    """

    matrix: np.ndarray  # (2, 2), Å per µm
    offset: np.ndarray  # (2,), Å

    @classmethod
    def fit(cls, shift_um: np.ndarray, position: np.ndarray) -> "ShiftCalibration":
        """Least-squares fit to placements given as (n, 2) arrays."""
        if len(shift_um) < 3:
            raise ValueError("the calibration needs at least three placements")
        design = np.column_stack([shift_um, np.ones(len(shift_um))])
        if np.linalg.matrix_rank(design) < 3:
            raise ValueError("the image shifts lie on a line")
        solution = np.linalg.lstsq(design, position, rcond=None)[0]
        return cls(matrix=solution[:2].T, offset=solution[2])

    def predict(self, shift_um: np.ndarray) -> np.ndarray:
        return shift_um @ self.matrix.T + self.offset
