import numpy as np
import pytest

from magpies.geometry import Similarity, index_to_physical, physical_to_index

POINTS = np.array([[0.0, 0.0, 0.0], [100.0, -50.0, 20.0], [3.0, 4.0, 5.0]])


@pytest.fixture
def transform():
    return Similarity.from_parameters(
        scale=1.02, rotation_deg=(2.0, -3.0, 84.0), translation=(500.0, -200.0, 30.0)
    )


def test_identity_leaves_points_unchanged():
    np.testing.assert_allclose(Similarity.identity().apply(POINTS), POINTS)


def test_positive_rotation_about_z_turns_x_towards_y():
    t = Similarity.from_parameters(rotation_deg=(0, 0, 90))
    np.testing.assert_allclose(t.apply([[1.0, 0, 0]]), [[0, 1.0, 0]], atol=1e-12)


def test_scale_and_rotation_act_before_translation():
    t = Similarity.from_parameters(
        scale=2.0, rotation_deg=(0, 0, 90), translation=(10.0, 0, 0)
    )
    np.testing.assert_allclose(t.apply([[1.0, 0, 0]]), [[10.0, 2.0, 0]], atol=1e-12)


def test_rotation_about_a_centre_keeps_the_centre_fixed():
    centre = (100.0, 200.0, 50.0)
    t = Similarity.from_parameters(scale=1.05, rotation_deg=(5, 0, 30), centre=centre)
    np.testing.assert_allclose(t.apply([centre]), [centre])


def test_inverse_undoes_the_transform(transform):
    np.testing.assert_allclose(
        transform.inverse().apply(transform.apply(POINTS)), POINTS, atol=1e-9
    )


def test_chaining_applies_the_right_hand_transform_first(transform):
    other = Similarity.from_parameters(scale=0.5, translation=(1.0, 2.0, 3.0))
    np.testing.assert_allclose(
        (other @ transform).apply(POINTS), other.apply(transform.apply(POINTS))
    )


def test_scale_is_recovered_from_the_matrix(transform):
    assert transform.scale == pytest.approx(1.02)


def test_mirrored_matrix_is_rejected():
    with pytest.raises(ValueError, match="mirror"):
        Similarity(np.diag([-1.0, 1.0, 1.0, 1.0]))


def test_anisotropic_matrix_is_rejected():
    with pytest.raises(ValueError, match="similarity"):
        Similarity(np.diag([1.0, 1.0, 1.1, 1.0]))


def test_array_index_z_y_x_maps_to_physical_x_y_z():
    points = index_to_physical([[1, 2, 3]], voxel_size=(10.0, 20.0, 30.0))
    np.testing.assert_allclose(points, [[30.0, 40.0, 30.0]])


def test_physical_to_index_is_the_inverse():
    index = [[1.5, 2.0, 3.25]]
    voxel_size = (8.0, 9.0, 10.0)
    points = index_to_physical(index, voxel_size)
    np.testing.assert_allclose(physical_to_index(points, voxel_size), index)
