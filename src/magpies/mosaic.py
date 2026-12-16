"""Lay several small volumes out in one large volume, each at a known place."""

import numpy as np
import torch
from numpy.typing import ArrayLike

from magpies.geometry import Similarity
from magpies.preprocess import fourier_resample
from magpies.resample import resample, volume_centre


def fading_window(shape: tuple[int, int, int], ramp: int) -> torch.Tensor:
    """1 inside, falling smoothly to almost 0 over ramp voxels at every face."""
    window = torch.ones(())
    for size in shape:
        to_face = torch.minimum(torch.arange(size), size - 1 - torch.arange(size))
        rise = ((to_face + 0.5) / ramp).clamp(max=1)
        window = window[..., None] * (0.5 - 0.5 * torch.cos(torch.pi * rise))
    return window


def add_tile(
    canvas: torch.Tensor,
    volume: torch.Tensor,
    voxel_size: ArrayLike,
    movement: Similarity,
    corner: tuple[int, int, int],
    shape: tuple[int, int, int],
    ramp: int = 8,
) -> Similarity:
    """Add volume to a box of canvas, moved about the middle of the box.

    corner, shape: first voxel and size of the box as [z, y, x]. The canvas has the
    voxel size of volume. Returns the transform from volume to canvas positions.
    """
    voxel_size = np.asarray(voxel_size, dtype=float)
    start = np.array(corner[::-1]) * voxel_size
    from_centre = Similarity.from_parameters(
        translation=-volume_centre(volume.shape, voxel_size)
    )
    to_box = Similarity.from_parameters(translation=volume_centre(shape, voxel_size))
    in_box = to_box @ movement @ from_centre
    # Linear interpolation blurs fine detail, less so between finer voxels.
    fine, fine_voxel = fourier_resample(volume, voxel_size, voxel_size.mean() / 2)
    tile = resample(fine, fine_voxel, shape, voxel_size, in_box.inverse())
    box = tuple(slice(c, c + n) for c, n in zip(corner, shape, strict=True))
    canvas[box] += tile * fading_window(shape, ramp).to(canvas.device)
    return Similarity.from_parameters(translation=start) @ in_box
