import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates

from magpies.checkerboard import filtered_pair, tiles
from magpies.geometry import Similarity
from magpies.pyramid import open_pyramid, write_pyramid

COARSE, FINE = np.full(3, 40.0), np.full(3, 10.0)
TRUTH = Similarity.from_parameters(1.03, (1.0, -1.0, 4.0), (900.0, 700.0, 150.0))


@pytest.fixture(scope="module")
def volumes(tmp_path_factory):
    """Random structures in a coarse volume, and a finer, noisy cut-out of them."""
    folder = tmp_path_factory.mktemp("volumes")
    rng = np.random.default_rng(1)
    around = gaussian_filter(rng.normal(size=(30, 90, 90)), 1.5)
    around /= around.std()
    index = np.moveaxis(np.indices((40, 160, 160)), 0, -1)[..., ::-1]
    where = TRUTH.apply(index.reshape(-1, 3) * FINE) / COARSE
    high = map_coordinates(around, where[:, ::-1].T, order=1).reshape(40, 160, 160)
    high += rng.normal(size=high.shape)
    for name, data, voxel in (("around", around, COARSE), ("high", high, FINE)):
        write_pyramid(
            data.astype(np.float32), voxel, folder / f"{name}.zarr", coarsest=80
        )
    return open_pyramid(folder / "high.zarr"), open_pyramid(folder / "around.zarr")


def similarity(pair):
    inside = np.isfinite(pair.high) & np.isfinite(pair.around)
    assert inside.mean() > 0.4
    return np.corrcoef(pair.high[inside], pair.around[inside])[0, 1]


def test_correct_placement_shows_the_same_structures(volumes):
    high, around = volumes
    assert similarity(filtered_pair(high, TRUTH, around, Similarity.identity())) > 0.9


def test_wrong_placement_shows_different_structures(volumes):
    high, around = volumes
    wrong = Similarity.from_parameters(1.0, (0, 0, 0), (200.0, 0.0, 0.0)) @ TRUTH
    assert similarity(filtered_pair(high, wrong, around, Similarity.identity())) < 0.5


def test_both_transforms_are_relative_to_the_reference(volumes):
    high, around = volumes
    onward = Similarity.from_parameters(1.0, (0, 0, 30.0), (5000.0, -300.0, 80.0))
    assert similarity(filtered_pair(high, onward @ TRUTH, around, onward)) > 0.9


def test_result_covers_the_high_volume_in_the_reference(volumes):
    high, around = volumes
    pair = filtered_pair(high, TRUTH, around, Similarity.identity())
    middle = pair.translate + (np.array(pair.high.shape) - 1) / 2 * pair.scale
    expected = TRUTH.apply((np.array([160, 160, 40]) - 1) * FINE / 2)
    np.testing.assert_allclose(middle[::-1], expected, atol=2 * pair.scale.max())


def test_outside_the_high_volume_is_transparent(volumes):
    high, around = volumes
    turned = Similarity.from_parameters(1.0, (0, 0, 45.0), (1500.0, 700.0, 150.0))
    pair = filtered_pair(high, turned, around, Similarity.identity())
    assert np.isnan(tiles(pair, 4)[:, 0, 0]).all()


def test_tiles_alternate(volumes):
    high, around = volumes
    pair = filtered_pair(high, TRUTH, around, Similarity.identity())
    board = tiles(pair, 4)
    z, height, width = len(board) // 2, *board.shape[1:]
    for row in range(4):
        for column in range(4):
            y, x = int((row + 0.5) * height / 4), int((column + 0.5) * width / 4)
            source = pair.high if (row + column) % 2 == 0 else pair.around
            assert board[z, y, x] == source[z, y, x]


def test_full_detail_keeps_the_fine_structures_of_the_high_volume_only(volumes):
    high, around = volumes
    matched, full = (
        filtered_pair(high, TRUTH, around, Similarity.identity(), matched=m)
        for m in (True, False)
    )

    def finest(image, scale):
        step = round(20 / scale[2])  # compare steps of the same length
        return np.nanstd(np.diff(image[:, :, ::step], axis=2))

    assert finest(full.high, full.scale) > 2 * finest(matched.high, matched.scale)
    assert finest(full.around, full.scale) < 1.5 * finest(matched.around, matched.scale)


def test_full_detail_uses_every_pixel_of_the_high_volume(volumes):
    high, around = volumes
    pair = filtered_pair(high, TRUTH, around, Similarity.identity(), matched=False)
    assert pair.scale[2] < 1.5 * FINE[0]
