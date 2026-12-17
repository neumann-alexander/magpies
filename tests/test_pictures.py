import mrcfile
import numpy as np
import pytest

from magpies.geometry import Similarity
from magpies.pictures import checkerboard, detailed_pictures, matched_pictures


def write(path, data, voxel):
    with mrcfile.new(path) as mrc:
        mrc.set_data(data.astype(np.float32))
        mrc.voxel_size = voxel
    return path


@pytest.fixture
def volumes(tmp_path):
    fixed = np.random.default_rng(0).normal(size=(20, 80, 90))
    return (
        write(tmp_path / "moving.mrc", fixed[4:16, 10:50, 20:60], 40.0),
        write(tmp_path / "fixed.mrc", fixed, 40.0),
    )


def similarity(pictures):
    return np.corrcoef(*(p.ravel() for p in pictures))[0, 1]


def test_the_pictures_agree_at_the_right_place_only(volumes):
    right = Similarity.from_parameters(translation=(800, 400, 160))
    wrong = Similarity.from_parameters(translation=(1200, 800, 160))
    assert similarity(matched_pictures(*volumes, right)) > 0.99
    assert similarity(matched_pictures(*volumes, wrong)) < 0.5


def test_voxel_sizes_replace_the_headers(volumes):
    doubled = Similarity.from_parameters(translation=(1600, 800, 320))
    assert similarity(matched_pictures(*volumes, doubled, 80.0, 80.0)) > 0.99


def test_the_checkerboard_starts_with_the_moving_volume():
    board = checkerboard(np.ones((10, 10)), np.zeros((10, 10)))
    assert board[:2, :2].all() and not board[:2, 2:4].any() and board[2:4, 2:4].all()


def test_detailed_pictures_keep_the_voxels_of_the_smaller_volume(tmp_path):
    coarse = np.random.default_rng(0).normal(size=(10, 30, 30))
    fine = np.kron(coarse[2:8, 5:20, 10:25], np.ones((4, 4, 4)))
    stripes = np.where(np.arange(60) % 2, 3.0, -3.0)  # too fine for the larger volume
    moving = write(tmp_path / "moving.mrc", fine + stripes, 10.0)
    fixed = write(tmp_path / "fixed.mrc", coarse, 40.0)
    # The middle of a coarse voxel lies 15 Å behind the middle of its first fine one.
    right = Similarity.from_parameters(translation=(385, 185, 65))
    sharp, around = detailed_pictures(moving, fixed, right)
    assert sharp.shape == around.shape == (60, 60)
    assert np.abs(np.diff(sharp, axis=1)).mean() > 1
    assert np.abs(np.diff(around, axis=1)).mean() < 0.5

    def agreement(x, y, z):
        placement = Similarity.from_parameters(translation=(x, y, z))
        pictures = detailed_pictures(moving, fixed, placement)
        return similarity([p.reshape(15, 4, 15, 4).mean((1, 3)) for p in pictures])

    assert agreement(385, 185, 65) > 0.6
    assert agreement(505, 185, 65) < 0.2
    assert agreement(385, 185, 265) < 0.2
