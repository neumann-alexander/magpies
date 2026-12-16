import numpy as np
import pytest

from magpies.geometry import Similarity
from magpies.landmarks import (
    Landmarks,
    fit_similarity,
    leave_one_out,
    summary,
    write_picked,
)

HEADER = "feature,hm_x,hm_y,hm_z,mm_x,mm_y,mm_z,note\n"


def test_indices_become_positions(tmp_path):
    path = tmp_path / "001.csv"
    path.write_text(HEADER + "ribosome,10,20,30,1,2,3,clear\nmembrane,0,0,1,0,0,1,\n")
    found = Landmarks.read(path, hm_voxel=11.0, mm_voxel=40.0)
    assert found.names == ["ribosome", "membrane"]
    np.testing.assert_allclose(found.hm, [(110, 220, 330), (0, 0, 11)])
    np.testing.assert_allclose(found.mm, [(40, 80, 120), (0, 0, 40)])


def test_note_is_optional_and_zyx_columns_are_turned_around(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("feature,hm_x,hm_y,hm_z,mm_x,mm_y,mm_z\na,30,20,10,3,2,1\n")
    found = Landmarks.read(path, hm_voxel=11.0, mm_voxel=40.0, zyx=True)
    np.testing.assert_allclose(found.hm, [(110, 220, 330)])
    np.testing.assert_allclose(found.mm, [(40, 80, 120)])


def test_missing_column_is_named(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("feature,hm_x,hm_y,hm_z,mm_x,mm_y\na,1,1,1,1,1\n")
    with pytest.raises(ValueError, match="mm_z"):
        Landmarks.read(path, hm_voxel=11.0, mm_voxel=40.0)


TRUTH = Similarity.from_parameters(1.03, (1, -2, 5), (5000, 6000, 700))


def clicked(count=8, noise=0.0):
    rng = np.random.default_rng(0)
    points = rng.uniform((0, 0, 0), (6000, 6000, 700), (count, 3))
    return points, TRUTH.apply(points) + rng.normal(scale=noise, size=points.shape)


def test_exact_landmarks_return_the_transform():
    np.testing.assert_allclose(fit_similarity(*clicked()).matrix, TRUTH.matrix)


def test_fit_is_never_a_mirror():
    points = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1.0)])
    fit = fit_similarity(points, points * (1, 1, -1))
    assert np.linalg.det(fit.matrix[:3, :3]) > 0


def test_too_few_or_collinear_landmarks_are_refused():
    points = np.array([(0, 0, 0), (1, 1, 1), (2, 2, 2), (3, 3, 3.0)])
    with pytest.raises(ValueError, match="line"):
        fit_similarity(points, points)
    with pytest.raises(ValueError, match="three"):
        fit_similarity(points[:2], points[:2])


def test_leave_one_out_shows_the_clicking_error():
    exact = leave_one_out(*clicked())
    np.testing.assert_allclose(exact, 0, atol=1e-6)
    noisy = leave_one_out(*clicked(count=40, noise=30.0))
    assert np.sqrt((noisy**2).mean()) == pytest.approx(30, rel=0.2)


def test_summary_separates_sideways_from_depth():
    errors = np.array([(3.0, 4.0, 0.0), (0.0, 5.0, 10.0)])
    distances = summary(errors)
    np.testing.assert_allclose(distances.xy, (5, 5))
    np.testing.assert_allclose(distances.z, (0, 10))
    assert distances.rms_xy == pytest.approx(5)
    assert distances.rms_z == pytest.approx(np.sqrt(50))


def test_picked_points_are_paired_by_order_and_read_back(tmp_path):
    hm_zyx, mm_zyx = [(1, 2, 3), (4, 5.5, 6)], [(7, 8, 9), (10, 11, 12)]
    write_picked(tmp_path / "a.csv", hm_zyx, mm_zyx)
    found = Landmarks.read(tmp_path / "a.csv", hm_voxel=1.0, mm_voxel=1.0)
    assert found.names == ["1", "2"]
    np.testing.assert_allclose(found.hm, [(3, 2, 1), (6, 5.5, 4)])
    np.testing.assert_allclose(found.mm, [(9, 8, 7), (12, 11, 10)])


def test_unequal_picks_are_refused(tmp_path):
    with pytest.raises(ValueError, match="2 points in HM but 1 in MM"):
        write_picked(tmp_path / "a.csv", [(1, 2, 3)] * 2, [(1, 2, 3)])
    assert not (tmp_path / "a.csv").exists()
