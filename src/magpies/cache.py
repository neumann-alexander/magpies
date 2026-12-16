"""Keep decompressed chunks in memory, so moving through a volume stays fast."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np

# With the chunks of magpies.pyramid (2 MB each) this is at most 16 GB.
MAX_CHUNKS = 8192

_pool = ThreadPoolExecutor(max_workers=8)


class CachedLevel:
    """One level of a pyramid; reads blocks given as three slices."""

    def __init__(self, source):
        self._source = source
        self.shape = source.shape
        self.dtype = source.dtype

    def __getitem__(self, key: tuple[slice, slice, slice]) -> np.ndarray:
        low = [k.start for k in key]
        high = [min(k.stop, n) for k, n in zip(key, self.shape, strict=True)]
        size = self._source.chunks
        touched = [
            range(a // n, (b - 1) // n + 1)
            for a, b, n in zip(low, high, size, strict=True)
        ]
        out = np.empty([b - a for a, b in zip(low, high, strict=True)], self.dtype)

        def copy(index):
            chunk = _read_chunk(self, index)
            start = [i * n for i, n in zip(index, size, strict=True)]
            begin = np.maximum(low, start)
            end = np.minimum(high, np.add(start, chunk.shape))
            into = tuple(map(slice, begin - low, end - low))
            out[into] = chunk[tuple(map(slice, begin - start, end - start))]

        list(_pool.map(copy, product(*touched)))
        return out


@lru_cache(maxsize=MAX_CHUNKS)
def _read_chunk(level: CachedLevel, index: tuple[int, int, int]) -> np.ndarray:
    return level._source[
        tuple(
            slice(i * n, (i + 1) * n)
            for i, n in zip(index, level._source.chunks, strict=True)
        )
    ]
