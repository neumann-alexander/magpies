import mrcfile
import numpy as np
import pytest

from magpies.geometry import Similarity
from magpies.pictures import checkerboard, matched_pictures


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
