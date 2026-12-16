import mrcfile
import numpy as np
import pytest

from magpies.io.mrc import read_volume


def write_mrc(path, data, voxel_size=10.0, origin=(0.0, 0.0, 0.0)):
    with mrcfile.new(path) as mrc:
        mrc.set_data(data)
        mrc.voxel_size = voxel_size
        mrc.header.origin = origin


@pytest.fixture
def data():
    return np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)


def test_data_is_indexed_z_y_x(tmp_path, data):
    write_mrc(tmp_path / "v.mrc", data)
    volume = read_volume(tmp_path / "v.mrc")
    assert volume.data.shape == (2, 3, 4)
    np.testing.assert_array_equal(volume.data, data)


def test_voxel_size_and_origin_are_in_angstrom_and_ordered_x_y_z(tmp_path, data):
    write_mrc(tmp_path / "v.mrc", data, voxel_size=(8.0, 9.0, 10.0), origin=(1, 2, 3))
    volume = read_volume(tmp_path / "v.mrc")
    np.testing.assert_allclose(volume.voxel_size, (8.0, 9.0, 10.0))
    np.testing.assert_allclose(volume.origin, (1.0, 2.0, 3.0))


def test_extent_is_physical_size_in_x_y_z(tmp_path, data):
    write_mrc(tmp_path / "v.mrc", data, voxel_size=10.0)
    volume = read_volume(tmp_path / "v.mrc")
    np.testing.assert_allclose(volume.extent, (40.0, 30.0, 20.0))


def test_missing_voxel_size_is_rejected(tmp_path, data):
    write_mrc(tmp_path / "v.mrc", data, voxel_size=0.0)
    with pytest.raises(ValueError, match="voxel size"):
        read_volume(tmp_path / "v.mrc")


def test_permuted_axes_are_rejected(tmp_path, data):
    write_mrc(tmp_path / "v.mrc", data)
    with mrcfile.open(tmp_path / "v.mrc", mode="r+") as mrc:
        mrc.header.mapc, mrc.header.mapr, mrc.header.maps = 3, 2, 1
    with pytest.raises(ValueError, match="axis order"):
        read_volume(tmp_path / "v.mrc")
