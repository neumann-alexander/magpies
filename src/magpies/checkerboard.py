"""Alternate tiles of two registered volumes, to judge a placement by eye.

Both volumes are cut on the same grid and filtered to the detail they share. A
misplaced volume then shows as a step wherever a membrane crosses a tile edge.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter1d

from magpies.geometry import Similarity
from magpies.pyramid import Pyramid
from magpies.reslice import resample, reslice

# Band of structures to keep, in voxels of the coarser volume.
FINEST, COARSEST = 0.75, 6.0


@dataclass(frozen=True)
class Pair:
    """Both volumes on one grid; scale and translate are (z, y, x) in Å."""

    high: np.ndarray
    around: np.ndarray
    scale: np.ndarray
    translate: np.ndarray


def filtered_pair(
    high: Pyramid,
    high_to_reference: Similarity,
    around: Pyramid,
    around_to_reference: Similarity,
    depth: float = 200.0,
) -> Pair:
    """Cut both volumes on the grid of the high one, averaging over depth Å."""
    view = reslice(high, high_to_reference)
    # The shared detail is coarser than the high volume: half its x and y is enough.
    level = min(1, len(view.levels) - 1)
    grid = view.levels[level]
    scale = view.scale * [1, 2**level, 2**level]
    translate = view.translate + (scale - view.scale) / 2
    other = resample(around, around_to_reference, scale, translate, grid.shape)
    coarse = around.voxel_size.max() * around_to_reference.scale / scale
    high_image, around_image = (
        _filter(np.asarray(image), coarse, depth / scale[0]) for image in (grid, other)
    )
    return Pair(high_image, around_image, scale, translate)


def tiles(pair: Pair, count: int) -> np.ndarray:
    """A board of count x count tiles; NaN, so transparent, outside the high volume."""
    row, column = (np.arange(size) * count // size for size in pair.high.shape[1:])
    from_high = (row[:, None] + column) % 2 == 0
    board = np.where(from_high, pair.high, pair.around)
    board[np.isnan(pair.high)] = np.nan
    return board


def _filter(image: np.ndarray, coarse: np.ndarray, depth: float) -> np.ndarray:
    """Band-pass, average over depth and scale to unit contrast."""
    outside = np.isnan(image)
    image = np.where(outside, np.nanmean(image), image)
    image = gaussian_filter(image, FINEST * coarse) - gaussian_filter(
        image, COARSEST * coarse, truncate=2
    )
    image = uniform_filter1d(image, max(round(depth), 1), axis=0)
    image[outside] = np.nan
    return (image - np.nanmean(image)) / np.nanstd(image)
