import numpy as np
import pytest

from magpies.geometry import Similarity, index_to_physical
from magpies.pyramid import open_pyramid, write_pyramid
from magpies.reslice import reslice

VOXEL = np.array([10.0, 10.0, 10.0])


def position_coded(shape):
    """A volume whose value is a linear function of position, exact under linear
    interpolation and block averaging."""
    index = np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), axis=-1)
    return code(index_to_physical(index, VOXEL)).astype(np.float32)


def code(points):
    return points @ np.array([1.0, 0.1, 10.0]) / 100


@pytest.fixture
def pyramid(tmp_path):
    write_pyramid(position_coded((40, 64, 80)), VOXEL, tmp_path / "v.zarr", coarsest=20)
    return open_pyramid(tmp_path / "v.zarr")


def drawn_positions(view, level):
    """Where napari draws each voxel of a level, as (x, y, z) in the reference."""
    factors = np.array(view.levels[0].shape) / view.levels[level].shape
    index = np.stack(
        np.meshgrid(*map(np.arange, view.levels[level].shape), indexing="ij"), axis=-1
    )
    centre = index * factors + (factors - 1) / 2
    return (centre * view.scale + view.translate)[..., ::-1]


@pytest.mark.parametrize("level", [0, 1, 2])
@pytest.mark.parametrize(
    "transform",
    [
        Similarity.identity(),
        Similarity.from_parameters(1.02, (4.0, -3.0, 85.0), (500.0, -200.0, 70.0)),
    ],
)
def test_every_level_shows_the_source_at_the_right_place(pyramid, transform, level):
    view = reslice(pyramid, transform)
    shown = np.asarray(view.levels[level])
    expected = code(transform.inverse().apply(drawn_positions(view, level)))
    inside = np.isfinite(shown)
    assert inside.mean() > 0.3
    # Edge blocks of odd-sized levels repeat the last voxel, so compare the interior.
    error = np.abs(shown - expected)[inside]
    assert np.percentile(error, 99) < 1e-3


def test_identity_returns_the_stored_voxels(pyramid):
    view = reslice(pyramid, Similarity.identity())
    shown = np.asarray(view.levels[0][7])
    np.testing.assert_allclose(shown[:64, :80], pyramid.levels[0][7], atol=1e-5)


def test_windowing_is_lazy_and_matches_the_full_array(pyramid):
    transform = Similarity.from_parameters(1.0, (3.0, 2.0, 10.0))
    level = reslice(pyramid, transform).levels[1]
    window = level[(slice(None), slice(4, 20, 1), slice(6, 30, 1))]
    assert not isinstance(window, np.ndarray)
    np.testing.assert_allclose(
        np.asarray(window[(12, slice(None), slice(None))]),
        np.asarray(level)[12, 4:20, 6:30],
        atol=1e-4,
    )


def test_outside_the_volume_is_nan(pyramid):
    view = reslice(pyramid, Similarity.from_parameters(1.0, (0.0, 0.0, 45.0)))
    assert np.isnan(np.asarray(view.levels[0][20])[0, 0])


def test_level_sizes_have_exact_power_of_two_ratios(pyramid):
    view = reslice(pyramid, Similarity.from_parameters(1.0, (2.0, 0.0, 33.0)))
    full = np.array(view.levels[0].shape)
    for k, level in enumerate(view.levels):
        np.testing.assert_array_equal(full / level.shape, (1, 2**k, 2**k))
