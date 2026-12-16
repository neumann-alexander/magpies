"""Chain two registrations and carry their errors along, as in HM to MM to LM."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike

from magpies.geometry import Similarity

Z_90 = 1.645  # 90 % of normally distributed errors are within this many sd
RADIUS_90 = 2.146  # the same for the length of an error in two directions


@dataclass(frozen=True)
class Link:
    """One registration and how uncertain it is. Lengths in Å.

    centre: position in the moving volume that covariance refers to, usually its middle.
    covariance: (3, 3) of the error of that position in the fixed volume.
    rotation_sd_deg: standard deviations about the x, y and z axes of the fixed volume.
    scale_sd: standard deviation of the scale, relative.
    """

    transform: Similarity
    centre: np.ndarray
    covariance: np.ndarray
    rotation_sd_deg: ArrayLike = (0.0, 0.0, 0.0)
    scale_sd: float = 0.0

    def covariance_at(self, point: ArrayLike) -> np.ndarray:
        """Covariance in the fixed volume for a position in the moving volume.

        Away from the centre, errors of rotation and scale add to the one of position.
        """
        arm = np.subtract(*self.transform.apply([point, self.centre]))
        turns = np.cross(np.diag(np.deg2rad(self.rotation_sd_deg)), arm)
        growth = self.scale_sd * arm
        return self.covariance + turns.T @ turns + np.outer(growth, growth)


@dataclass(frozen=True)
class ChainedPlacement:
    """Where the centre of the first link's moving volume lands, with its error.

    from_first and from_second are the parts of the covariance caused by each link.
    """

    transform: Similarity
    position: np.ndarray
    from_first: np.ndarray
    from_second: np.ndarray

    @property
    def covariance(self) -> np.ndarray:
        return self.from_first + self.from_second

    @property
    def dominant(self) -> tuple[str, ...]:
        """Which link causes more of the error in x, y and z."""
        larger = np.diag(self.from_first) > np.diag(self.from_second)
        return tuple("first" if f else "second" for f in larger)


def chain(first: Link, second: Link) -> ChainedPlacement:
    """Apply first, then second. Their errors are taken as independent."""
    transform = second.transform @ first.transform
    linear = second.transform.matrix[:3, :3]
    return ChainedPlacement(
        transform,
        transform.apply([first.centre])[0],
        linear @ first.covariance @ linear.T,
        second.covariance_at(first.transform.apply([first.centre])[0]),
    )


def with_in_plane(covariance: np.ndarray, in_plane: float | None) -> np.ndarray:
    """Take the x and y errors from spread.in_plane of a registration, in Å.

    That is the length which 90 % of the errors in xy stay below; x and y share it
    equally. Without a finite value the covariance is returned as it is.
    """
    if in_plane is None or not np.isfinite(in_plane):
        return covariance
    changed = np.zeros((3, 3))
    changed[2, 2] = covariance[2, 2]
    changed[[0, 1], [0, 1]] = (in_plane / RADIUS_90) ** 2
    return changed


def bound_90(covariance: np.ndarray) -> np.ndarray:
    """Error in x, y and z that 90 % of normally distributed errors stay below."""
    return Z_90 * np.sqrt(np.diag(covariance))


def overlapping(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two footprints, as from magpies.reslice.outline, overlap in x and y.

    Two convex shapes are apart if a line along one of their edges separates them.
    """
    a, b = a[:, :2], b[:, :2]
    for shape in (a, b):
        for start, end in pairwise(np.vstack([shape, shape[:1]])):
            across = np.array([start[1] - end[1], end[0] - start[0]])
            if (a @ across).max() <= (b @ across).min() or (b @ across).max() <= (
                a @ across
            ).min():
                return False
    return True
