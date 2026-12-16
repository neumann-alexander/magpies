import numpy as np
import pytest

from magpies.cache import CachedLevel


class CountingArray:
    """Stands in for a zarr array and counts how often it is read."""

    def __init__(self, data, chunks):
        self.data, self.chunks, self.reads = data, chunks, 0
        self.shape, self.dtype = data.shape, data.dtype

    def __getitem__(self, key):
        self.reads += 1
        return self.data[key]


@pytest.fixture
def source():
    data = np.arange(10 * 20 * 30, dtype=np.float32).reshape(10, 20, 30)
    return CountingArray(data, (4, 8, 8))


@pytest.mark.parametrize(
    "key",
    [
        np.s_[0:10, 0:20, 0:30],
        np.s_[3:5, 7:9, 15:30],
        np.s_[4:5, 8:16, 0:8],
        np.s_[9:10, 19:20, 29:30],
        np.s_[8:12, 0:99, 25:99],  # ends outside
    ],
)
def test_returns_the_same_values_as_the_source(source, key):
    np.testing.assert_array_equal(CachedLevel(source)[key], source.data[key])


def test_repeated_reads_do_not_touch_the_source(source):
    level = CachedLevel(source)
    level[2:3, 0:20, 0:30]
    reads = source.reads
    level[1:2, 0:20, 0:30]
    assert source.reads == reads


def test_changing_the_returned_block_does_not_change_the_cache(source):
    level = CachedLevel(source)
    level[0:4, 0:8, 0:8][:] = -1
    np.testing.assert_array_equal(level[0:4, 0:8, 0:8], source.data[0:4, 0:8, 0:8])
