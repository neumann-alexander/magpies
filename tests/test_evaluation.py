import pytest

from magpies.evaluation import registration_error
from magpies.geometry import Similarity

SHAPE, VOXEL = (11, 101, 101), (10.0, 10.0, 10.0)


def test_perfect_result_has_no_error():
    t = Similarity.from_parameters(scale=1.1, rotation_deg=(1, 2, 3))
    assert registration_error(t, t, SHAPE, VOXEL).worst == pytest.approx(0, abs=1e-9)


def test_shift_is_split_into_in_plane_and_depth():
    shifted = Similarity.from_parameters(translation=(3.0, 4.0, 12.0))
    error = registration_error(shifted, Similarity.identity(), SHAPE, VOXEL)
    assert error.in_plane == pytest.approx(5.0)
    assert error.depth == pytest.approx(12.0)
    assert error.mean == error.p95 == pytest.approx(13.0)


def test_scale_error_is_largest_at_the_corners():
    scaled = Similarity.from_parameters(scale=1.01, centre=(500.0, 500.0, 50.0))
    error = registration_error(scaled, Similarity.identity(), SHAPE, VOXEL)
    assert error.worst == pytest.approx(0.01 * (500**2 + 500**2 + 50**2) ** 0.5)
    assert error.mean < error.p95 < error.worst
