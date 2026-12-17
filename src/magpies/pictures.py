"""Pictures that show by eye whether a volume was placed well."""

from os import PathLike

import numpy as np
import torch

from magpies.geometry import Similarity
from magpies.io.mrc import read_volume
from magpies.preprocess import bandpass, fourier_resample
from magpies.resample import crop_to_footprint, resample

TILES = 5


def _projection(volume: torch.Tensor, voxel: np.ndarray) -> np.ndarray:
    """Band-passed depth average; a spread of one makes pictures comparable."""
    image = bandpass(volume.mean(0), voxel[:2], 30 * voxel[0], 2.5 * voxel[0]).numpy()
    return image / (image.std() or 1)


def matched_pictures(
    moving: str | PathLike[str],
    fixed: str | PathLike[str],
    transform: Similarity,
    moving_voxel: float | None = None,
    fixed_voxel: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Depth averages of a volume and of the place in the fixed one where it was put.

    The voxel sizes are in Å and replace those in the file headers. Only the part of
    the fixed volume that is needed is read.
    """
    target = read_volume(fixed, fixed_voxel)
    source = read_volume(moving, moving_voxel)
    data = torch.as_tensor(np.array(source.data, dtype=np.float32))
    volume, voxel = fourier_resample(data, source.voxel_size, target.voxel_size[0])
    margin = 2 * target.voxel_size.max()
    part, start = crop_to_footprint(
        target.data, target.voxel_size, transform, volume.shape, voxel, margin
    )
    into_part = Similarity.from_parameters(translation=-start) @ transform
    part = torch.as_tensor(np.array(part, dtype=np.float32))
    # Places outside the fixed volume become zero, which should be its average.
    part = resample(
        part - part.mean(), target.voxel_size, volume.shape, voxel, into_part
    )
    return _projection(volume, voxel), _projection(part, voxel)


def checkerboard(moving: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """The moving picture in every other tile, the fixed one in between."""
    y, x = (np.arange(n) * TILES // n for n in moving.shape)
    return np.where((y[:, None] + x) % 2 == 0, moving, fixed)
