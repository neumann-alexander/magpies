import numpy as np
import pytest
from conftest import VOXEL, structure

from magpies.geometry import Similarity
from magpies.resample import resample
from magpies.residuals import fit_small_similarity, patch_shifts


def grid():
    x, y = np.meshgrid(np.linspace(-20000, 20000, 5), np.linspace(-20000, 20000, 5))
    return np.stack([x.ravel(), y.ravel(), np.zeros(25)], axis=1)


def test_small_similarity_is_recovered():
    truth = Similarity.from_parameters(1.0005, (0.05, -0.04, 0.06), (20, -30, 100))
    points = grid()
    fit = fit_small_similarity(points, truth.apply(points) - points)
    np.testing.assert_allclose(fit.shift, (20, -30, 100), atol=0.1)
    np.testing.assert_allclose(fit.rotation_deg, (0.05, -0.04, 0.06), atol=1e-3)
    assert fit.scale == pytest.approx(0.0005, abs=1e-5)
    np.testing.assert_allclose(fit.residuals, 0, atol=0.1)


def test_local_distortion_stays_in_the_residuals():
    points = grid()
    local = np.random.default_rng(0).normal(scale=50, size=points.shape)
    fit = fit_small_similarity(points, local)
    assert np.sqrt((fit.residuals**2).mean()) == pytest.approx(50, rel=0.2)


def test_patches_measure_the_shift_left_by_a_wrong_placement():
    fixed = structure((40, 120, 120))
    shape = (24, 96, 96)
    truth = Similarity.from_parameters(translation=(480, 480, 320))
    moving = resample(fixed, VOXEL, shape, VOXEL, truth)
    off = Similarity.from_parameters(translation=(60, -30, 80)) @ truth
    points, shifts, clear = patch_shifts(
        moving, VOXEL, fixed, VOXEL, off, patches=2, depths=range(-160, 161, 40)
    )
    assert clear.all()
    np.testing.assert_allclose(shifts, [(-60, 30, -80)] * 4, atol=8)
    middle = (np.array(shape[::-1]) - 1) / 2 * 40
    np.testing.assert_allclose(points.mean(0), off.apply([middle])[0], atol=25)
