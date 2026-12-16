"""Measure how far a registration is from the known answer."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from magpies.geometry import Similarity


@dataclass(frozen=True)
class RegistrationError:
    """Displacement in Å over the HM volume: the target registration error.

    mean, p95 and worst are over the full 3D displacement; in_plane and depth are
    the mean sizes of its xy and z parts.
    """

    mean: float
    p95: float
    worst: float
    in_plane: float
    depth: float


def registration_error(
    found: Similarity,
    truth: Similarity,
    hm_shape: tuple[int, int, int],
    hm_voxel: ArrayLike,
    points_per_axis: int = 21,
) -> RegistrationError:
    """Compare where two transforms put points spread evenly over the HM volume."""
    far = (np.array(hm_shape[::-1]) - 1) * np.asarray(hm_voxel)
    axes = [np.linspace(0, f, points_per_axis) for f in far]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    offset = found.apply(points) - truth.apply(points)
    distance = np.linalg.norm(offset, axis=1)
    return RegistrationError(
        mean=float(distance.mean()),
        p95=float(np.percentile(distance, 95)),
        worst=float(distance.max()),
        in_plane=float(np.linalg.norm(offset[:, :2], axis=1).mean()),
        depth=float(np.abs(offset[:, 2]).mean()),
    )
