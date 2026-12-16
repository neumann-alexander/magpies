"""Resample volumes through similarity transforms on the GPU."""

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import ArrayLike

from magpies.geometry import Similarity


def index_scaling(voxel_size: ArrayLike) -> np.ndarray:
    """4x4 matrix from array indices (i, j, k) along x, y, z to positions in Å."""
    return np.diag([*np.asarray(voxel_size, dtype=float), 1.0])


def grid_normalisation(shape: tuple[int, ...]) -> np.ndarray:
    """4x4 matrix from indices (i, j, k) to the [-1, 1] coordinates torch uses."""
    matrix = np.eye(4)
    for axis, size in enumerate(reversed(shape)):
        matrix[axis, axis] = 2 / size
        matrix[axis, 3] = 1 / size - 1
    return matrix


def resample(
    volume: torch.Tensor,
    voxel_size: ArrayLike,
    out_shape: tuple[int, int, int],
    out_voxel_size: ArrayLike,
    transform: Similarity,
) -> torch.Tensor:
    """Read volume at the transformed position of every output voxel.

    transform maps output positions to positions in volume, both in Å. Positions
    outside the volume become zero. volume is [z, y, x] or [channel, z, y, x].
    """
    channels = volume if volume.ndim == 4 else volume[None]
    to_source = (
        grid_normalisation(channels.shape[1:])
        @ np.linalg.inv(index_scaling(voxel_size))
        @ transform.matrix
        @ index_scaling(out_voxel_size)
        @ np.linalg.inv(grid_normalisation(out_shape))
    )
    theta = torch.as_tensor(to_source[:3], dtype=volume.dtype, device=volume.device)
    grid = F.affine_grid(theta[None], (1, 1, *out_shape), align_corners=False)
    out = F.grid_sample(channels[None], grid, align_corners=False)[0]
    return out if volume.ndim == 4 else out[0]


def volume_corners(shape: tuple[int, ...], voxel_size: ArrayLike) -> np.ndarray:
    """Positions (x, y, z) in Å of the eight outermost voxel centres."""
    far = (np.array(shape[::-1]) - 1) * np.asarray(voxel_size)
    return np.array(np.meshgrid(*[(0, f) for f in far])).reshape(3, -1).T


def volume_centre(shape: tuple[int, ...], voxel_size: ArrayLike) -> np.ndarray:
    """Position (x, y, z) in Å of the middle of the volume."""
    return (np.array(shape[::-1]) - 1) / 2 * np.asarray(voxel_size)


def crop_to_footprint(
    volume: torch.Tensor,
    voxel_size: ArrayLike,
    transform: Similarity,
    inner_shape: tuple[int, int, int],
    inner_voxel_size: ArrayLike,
    margin: float,
) -> tuple[torch.Tensor, np.ndarray]:
    """Cut out the part of volume that a transformed inner volume covers.

    Returns the crop and the position (x, y, z) in Å of its first voxel.
    """
    corners = transform.apply(volume_corners(inner_shape, inner_voxel_size))
    size = np.array(volume.shape[-3:][::-1])
    low = np.floor((corners.min(0) - margin) / voxel_size).astype(int)
    high = np.ceil((corners.max(0) + margin) / voxel_size).astype(int) + 1
    low, high = low.clip(0, size), high.clip(0, size)
    if np.any(high - low < 2):
        raise ValueError("the transformed volume lies outside the larger one")
    window = tuple(slice(a, b) for a, b in zip(low[::-1], high[::-1], strict=True))
    return volume[(..., *window)], low * np.asarray(voxel_size)
