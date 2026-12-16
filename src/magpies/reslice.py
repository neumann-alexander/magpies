"""Cut a transformed volume along the axes of the reference volume.

napari shows tilted layers incorrectly: it picks one slice of the tilted volume
instead of cutting through it. So each volume is resampled on demand, only for the
plane and the part that are on screen.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import zarr
from numpy.typing import ArrayLike
from scipy.ndimage import affine_transform

from magpies.geometry import Similarity
from magpies.pyramid import Pyramid

THREADS = 8
_pool = ThreadPoolExecutor(max_workers=THREADS)


@dataclass(frozen=True)
class ReslicedView:
    """scale and translate are (z, y, x) in Å and place levels[0] in the reference."""

    levels: list["ReslicedArray"]
    scale: np.ndarray
    translate: np.ndarray


class ReslicedArray:
    """Looks like an array; indexing is lazy and np.asarray does the resampling.

    Voxel i of this array shows position matrix @ i + offset of the source array.
    Positions outside the source are NaN, which napari draws as transparent.
    """

    dtype = np.dtype(np.float32)

    def __init__(
        self,
        source: zarr.Array,
        matrix: np.ndarray,
        offset: np.ndarray,
        window: tuple[range | int, ...],
    ):
        self._source = source
        self._matrix = matrix
        self._offset = offset
        self._window = window

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(w) for w in self._window if isinstance(w, range))

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    def __getitem__(self, key) -> "ReslicedArray":
        keys = iter(key if isinstance(key, tuple) else (key,))
        window = tuple(
            w[next(keys, slice(None))] if isinstance(w, range) else w
            for w in self._window
        )
        return ReslicedArray(self._source, self._matrix, self._offset, window)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        ranges = [w if isinstance(w, range) else range(w, w + 1) for w in self._window]
        matrix = self._matrix * [r.step for r in ranges]
        offset = self._matrix @ [r.start for r in ranges] + self._offset
        size = np.array([len(r) for r in ranges])

        # Read only the part of the source that this window touches.
        reach = matrix * (size - 1)
        low = np.floor(offset + np.minimum(reach, 0).sum(axis=1)).astype(int)
        high = np.ceil(offset + np.maximum(reach, 0).sum(axis=1)).astype(int) + 1
        low = np.maximum(low, 0)
        high = np.minimum(high, self._source.shape)
        if np.any(low >= high):
            out = np.full(size, np.nan, np.float32)
        else:
            block = self._source[tuple(map(slice, low, high))]
            out = np.empty(size, np.float32)
            split = int(size.argmax())

            def fill(part: range):
                begin = np.zeros(3)
                begin[split] = part.start
                into = [slice(None)] * 3
                into[split] = slice(part.start, part.stop)
                affine_transform(
                    block,
                    matrix,
                    offset - low + matrix @ begin,
                    output=out[tuple(into)],
                    output_shape=out[tuple(into)].shape,
                    order=1,
                    cval=np.nan,
                )

            edges = np.linspace(0, size[split], THREADS + 1).astype(int)
            parts = [range(a, b) for a, b in pairwise(edges) if b > a]
            list(_pool.map(fill, parts))
        return out.reshape(self.shape).astype(dtype or self.dtype, copy=False)


def outline(
    shape: tuple[int, int, int], voxel_size: ArrayLike, transform: Similarity
) -> np.ndarray:
    """Corners (x, y, z) in the reference of a volume's footprint at mid-depth.

    shape is [z, y, x], voxel_size is (x, y, z).
    """
    x, y, z = (np.array(shape[::-1]) - 1) * np.asarray(voxel_size)
    corners = [(0, 0, z / 2), (x, 0, z / 2), (x, y, z / 2), (0, y, z / 2)]
    return transform.apply(corners)


def reslice(pyramid: Pyramid, transform: Similarity) -> ReslicedView:
    """View a volume along the reference axes; transform maps volume to reference."""
    shape = np.array(pyramid.levels[0].shape)
    last = (shape[::-1] - 1) * pyramid.voxel_size
    corners = transform.apply(np.indices((2, 2, 2)).reshape(3, -1).T * last)
    spacing = pyramid.voxel_size.min() * transform.scale
    origin = corners.min(axis=0)
    count = np.ceil((np.ptp(corners, axis=0) / spacing).round(6)).astype(int)[::-1] + 1
    coarsest = 2 ** (len(pyramid.levels) - 1)
    # napari derives each level's voxel size from the ratio of the level shapes.
    count[1:] = -(-count[1:] // coarsest) * coarsest

    matrix, offset = _index_map(pyramid, transform, spacing, origin)
    levels = []
    for k, source in enumerate(pyramid.levels):
        factor = np.array([1, 2**k, 2**k])
        # Centre of the first coarse voxel, in fine voxels, in source and output alike.
        centre = (factor - 1) / 2
        levels.append(
            ReslicedArray(
                source,
                # Rounding keeps exact positions such as slice 0 inside the volume.
                np.round(matrix * factor / factor[:, None], 9),
                np.round((matrix @ centre + offset - centre) / factor, 9),
                tuple(map(range, count // factor)),
            )
        )
    return ReslicedView(levels, np.full(3, spacing), origin[::-1])


def resample(
    pyramid: Pyramid,
    transform: Similarity,
    scale: np.ndarray,
    translate: np.ndarray,
    shape: tuple[int, int, int],
) -> ReslicedArray:
    """View a volume on a given grid of the reference; scale and translate are
    (z, y, x) in Å."""
    matrix, offset = _index_map(pyramid, transform, scale[::-1], translate[::-1])
    return ReslicedArray(pyramid.levels[0], matrix, offset, tuple(map(range, shape)))


def _index_map(pyramid, transform, spacing, origin) -> tuple[np.ndarray, np.ndarray]:
    """Map a (z, y, x) index of the output to a fractional index of the source."""
    inverse = transform.inverse().matrix
    matrix = (inverse[:3, :3] * spacing / pyramid.voxel_size[:, None])[::-1, ::-1]
    offset = ((inverse[:3, :3] @ origin + inverse[:3, 3]) / pyramid.voxel_size)[::-1]
    return matrix, offset
