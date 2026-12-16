import numpy as np
import pytest

from magpies.pyramid import open_pyramid, write_pyramid


@pytest.fixture
def volume():
    return np.random.default_rng(0).normal(size=(5, 37, 50)).astype(np.float32)


def test_finest_level_is_lossless(tmp_path, volume):
    write_pyramid(volume, (8.0, 8.0, 8.0), tmp_path / "v.zarr", coarsest=16)
    pyramid = open_pyramid(tmp_path / "v.zarr")
    np.testing.assert_array_equal(pyramid.levels[0][:], volume)
    np.testing.assert_array_equal(pyramid.voxel_size, (8.0, 8.0, 8.0))


def test_levels_halve_xy_and_keep_z(tmp_path, volume):
    write_pyramid(volume, (8.0, 8.0, 8.0), tmp_path / "v.zarr", coarsest=16)
    shapes = [level.shape for level in open_pyramid(tmp_path / "v.zarr").levels]
    assert shapes == [(5, 37, 50), (5, 19, 25), (5, 10, 13)]


def test_coarse_voxels_are_block_means(tmp_path, volume):
    write_pyramid(volume, (8.0, 8.0, 8.0), tmp_path / "v.zarr", coarsest=16)
    level = open_pyramid(tmp_path / "v.zarr").levels[1][:]
    np.testing.assert_allclose(level[2, 3, 4], volume[2, 6:8, 8:10].mean(), rtol=1e-5)


def test_slabs_give_the_same_result_as_one_pass(tmp_path):
    volume = np.random.default_rng(1).normal(size=(300, 20, 20)).astype(np.float32)
    write_pyramid(volume, (1.0, 1.0, 1.0), tmp_path / "v.zarr", coarsest=10)
    level = open_pyramid(tmp_path / "v.zarr").levels[1][:]
    expected = volume.reshape(300, 10, 2, 10, 2).mean(axis=(2, 4))
    np.testing.assert_allclose(level, expected, atol=1e-6)


def test_metadata_places_every_level_in_physical_space(tmp_path, volume):
    """OME-Zarr 0.5: voxel centres of coarse levels are shifted by half a block."""
    import zarr

    write_pyramid(volume, (8.0, 8.0, 10.0), tmp_path / "v.zarr", coarsest=16)
    ome = zarr.open_group(tmp_path / "v.zarr", mode="r").attrs["ome"]
    assert ome["version"] == "0.5"
    multiscale = ome["multiscales"][0]
    assert [axis["name"] for axis in multiscale["axes"]] == ["z", "y", "x"]
    assert {axis["unit"] for axis in multiscale["axes"]} == {"angstrom"}
    scale, shift = multiscale["datasets"][2]["coordinateTransformations"]
    assert scale == {"type": "scale", "scale": [10.0, 32.0, 32.0]}
    assert shift == {"type": "translation", "translation": [0.0, 12.0, 12.0]}


def test_existing_output_is_not_overwritten(tmp_path, volume):
    write_pyramid(volume, (8.0, 8.0, 8.0), tmp_path / "v.zarr")
    with pytest.raises(FileExistsError):
        write_pyramid(volume, (8.0, 8.0, 8.0), tmp_path / "v.zarr")
