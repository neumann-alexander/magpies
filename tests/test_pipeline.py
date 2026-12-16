import numpy as np
import pytest
import torch

from magpies.evaluation import registration_error
from magpies.geometry import Similarity
from magpies.pipeline import (
    Settings,
    angles_to_search,
    depth_uncertainty,
    failed_checks,
    is_reliable,
    projection_correlation,
    register,
)
from magpies.preprocess import fourier_resample


def test_register_recovers_a_finer_sampled_volume_end_to_end(pair):
    fine, fine_voxel = fourier_resample(pair.hm, pair.voxel, 20.0)
    settings = Settings(
        longest=None,
        shortest=None,
        angle_step=2,
        angle_range=10,
        depth_starts=(*Settings.depth_starts, 5000),  # the last is outside MM
    )
    result = register(fine, fine_voxel, pair.mm, pair.voxel, settings=settings)
    error = registration_error(result.transform, pair.truth, fine.shape, fine_voxel)
    assert error.p95 < 6.0
    assert result.score > 0.8
    assert 0 <= result.depth_rival < 0.9
    assert result.projection_score > result.score
    assert np.isfinite(result.search.z_score)


def test_angles_to_search_stay_close_to_zero_on_both_sides():
    assert sorted(angles_to_search(step=2, limit=5)) == [0, 2, 4, 356, 358]
    assert len(angles_to_search(step=1, limit=180)) == 360


@pytest.mark.slow
def test_register_widens_the_search_for_an_unexpected_rotation(pair):
    settings = Settings(longest=None, shortest=None, angle_step=2, angle_range=10)
    volumes = (pair.voxel, pair.mm, pair.voxel)
    expected = register(pair.hm, *volumes, settings=settings)
    turned = register(torch.rot90(pair.hm, 1, (1, 2)), *volumes, settings=settings)
    assert not expected.widened
    assert turned.widened
    assert abs(turned.search.candidates[0].angle_deg) == pytest.approx(90, abs=10)
    centres = [r.transform.apply([pair.centre])[0] for r in (expected, turned)]
    assert np.linalg.norm(centres[0] - centres[1]) < 40


@pytest.mark.parametrize(
    (
        "runner_up",
        "score",
        "depth_rival",
        "projection_score",
        "error",
        "halves",
        "ok",
    ),
    [
        (0.3, 0.3, 0.3, 0.5, 20, 1.0, True),
        (0.95, 0.3, 0.3, 0.5, 20, 1.0, False),
        (0.3, 0.04, 0.3, 0.5, 20, 1.0, False),
        (0.3, 0.3, 0.98, 0.5, 20, 1.0, False),
        (0.3, 0.3, 0.3, 0.1, 20, 1.0, False),
        (0.3, 0.3, 0.3, 0.5, 90, 1.0, False),
        (0.3, 0.3, 0.3, 0.5, 20, 0.9, False),
    ],
)
def test_is_reliable_needs_every_kind_of_evidence(
    runner_up, score, depth_rival, projection_score, error, halves, ok
):
    found = is_reliable(runner_up, score, depth_rival, projection_score, error, halves)
    assert found is ok


def test_failed_checks_name_what_is_missing():
    assert failed_checks(0.3, 0.3, 0.3, 0.5, 20, 1.0) == []
    assert failed_checks(0.3, 0.3, 0.98, 0.1, np.inf, 1.0) == [
        "depth_rival",
        "projection_score",
        "depth_uncertainty",
    ]


def test_projection_correlation_drops_when_the_placement_slides_sideways(pair):
    usable = torch.ones(pair.hm.shape[1:], dtype=torch.bool)
    volumes = (pair.hm, pair.voxel, pair.mm, pair.voxel)
    shift = Similarity.from_parameters(translation=(200.0, 0, 0))
    assert projection_correlation(*volumes, pair.truth, usable) > 0.9
    assert projection_correlation(*volumes, shift @ pair.truth, usable) < 0.5


def test_depth_uncertainty_grows_with_noise_and_ignores_the_sign_of_the_shift(pair):
    usable = torch.ones(pair.hm.shape[1:], dtype=torch.bool)
    rest = (pair.voxel, pair.mm, pair.voxel, pair.truth, usable)
    noise = torch.randn(pair.hm.shape, generator=torch.Generator().manual_seed(9))
    clear = depth_uncertainty(pair.hm, *rest)
    noisy = depth_uncertainty(pair.hm + 3 * noise, *rest)
    assert 0 < clear < noisy < np.inf
    assert type(clear) is float  # NumPy numbers turn .reliable into a type JSON rejects


def test_depth_uncertainty_is_unlimited_if_another_depth_fits_better(pair):
    usable = torch.ones(pair.hm.shape[1:], dtype=torch.bool)
    wrong = Similarity.from_parameters(translation=(0, 0, 80.0)) @ pair.truth
    found = depth_uncertainty(pair.hm, pair.voxel, pair.mm, pair.voxel, wrong, usable)
    assert found == np.inf
