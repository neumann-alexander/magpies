"""Transforms between tomograms; docs/conventions.md defines the coordinates."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Similarity:
    """Rotation, translation and isotropic scale as a 4x4 matrix on (x, y, z) in Å."""

    matrix: np.ndarray

    def __post_init__(self):
        linear = self.matrix[:3, :3]
        determinant = np.linalg.det(linear)
        if determinant <= 0:
            raise ValueError("matrix contains a mirror or is singular")
        gram = linear.T @ linear / determinant ** (2 / 3)
        if not np.allclose(gram, np.eye(3), atol=1e-6):
            raise ValueError("matrix is not a similarity transform")

    @classmethod
    def identity(cls) -> "Similarity":
        return cls(np.eye(4))

    @classmethod
    def from_parameters(
        cls,
        scale: float = 1.0,
        rotation_deg: ArrayLike = (0.0, 0.0, 0.0),
        translation: ArrayLike = (0.0, 0.0, 0.0),
        centre: ArrayLike = (0.0, 0.0, 0.0),
    ) -> "Similarity":
        """Scale and rotate about centre, then translate.

        rotation_deg: angles about the fixed x, y and z axes, applied in that order.
        """
        rotation = Rotation.from_euler("xyz", rotation_deg, degrees=True)
        matrix = np.eye(4)
        matrix[:3, :3] = scale * rotation.as_matrix()
        matrix[:3, 3] = np.add(centre, translation) - matrix[:3, :3] @ centre
        return cls(matrix)

    @property
    def scale(self) -> float:
        return float(np.cbrt(np.linalg.det(self.matrix[:3, :3])))

    def apply(self, points: ArrayLike) -> np.ndarray:
        """Transform an (n, 3) array of points."""
        return np.asarray(points) @ self.matrix[:3, :3].T + self.matrix[:3, 3]

    def inverse(self) -> "Similarity":
        return Similarity(np.linalg.inv(self.matrix))

    def __matmul__(self, first: "Similarity") -> "Similarity":
        """Chain two transforms: (a @ b) applies b first, then a."""
        return Similarity(self.matrix @ first.matrix)


def index_to_physical(index: ArrayLike, voxel_size: ArrayLike) -> np.ndarray:
    """Convert array indices [z, y, x] to positions (x, y, z) in Å."""
    return np.asarray(index)[..., ::-1] * np.asarray(voxel_size)


def physical_to_index(points: ArrayLike, voxel_size: ArrayLike) -> np.ndarray:
    """Convert positions (x, y, z) in Å to fractional array indices [z, y, x]."""
    return (np.asarray(points) / np.asarray(voxel_size))[..., ::-1]
