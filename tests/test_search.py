import numpy as np
import pytest
import torch

from magpies.search import Prior, search_2d


def position_error(candidate, pair):
    return candidate.transform.apply([pair.centre]) - pair.truth.apply([pair.centre])


def test_2d_search_finds_position_angle_and_scale(pair):
    result = search_2d(
        pair.hm, pair.voxel, pair.mm, pair.voxel, angles=range(0, 360, 2)
    )
    best = result.candidates[0]
    assert np.abs(position_error(best, pair)[0, :2]).max() < 80
    assert best.angle_deg == pytest.approx(4.0, abs=2.0)
    assert best.transform.scale == pytest.approx(1.015, abs=0.011)
    assert result.z_score > 8


def test_prior_restricts_position_and_angle(pair):
    prior = Prior(centre=(1200.0, 3800.0), radius=600.0, angle_deg=0, angle_range=10)
    result = search_2d(
        pair.hm, pair.voxel, pair.mm, pair.voxel, angles=range(0, 360, 2), prior=prior
    )
    best = result.candidates[0]
    x, y, _ = best.transform.apply([pair.centre])[0]
    assert np.hypot(x - 1200, y - 3800) <= 600
    assert abs(best.angle_deg) <= 10
    assert not result.agrees_with_prior  # the free scan found the true position


def test_free_scan_agrees_with_a_correct_prior(pair):
    prior = Prior(centre=(2500.0, 2500.0), radius=600.0, angle_deg=0, angle_range=10)
    result = search_2d(
        pair.hm, pair.voxel, pair.mm, pair.voxel, angles=range(0, 360, 2), prior=prior
    )
    assert result.agrees_with_prior


def test_unrelated_volume_gives_a_weak_peak(pair):
    other = torch.randn(pair.hm.shape, generator=torch.Generator().manual_seed(9))
    result = search_2d(other, pair.voxel, pair.mm, pair.voxel, angles=range(0, 360, 10))
    assert result.z_score < 8


def test_thin_volume_is_matched_at_its_depth(pair):
    thin = pair.hm[:10]
    result = search_2d(
        thin, pair.voxel, pair.mm, pair.voxel, angles=range(-10, 11, 2), slab=None
    )
    centre = [[(n - 1) / 2 * 40.0 for n in reversed(thin.shape)]]
    found = result.candidates[0].transform.apply(centre)
    offset = np.abs(found - pair.truth.apply(centre))[0]
    assert offset[:2].max() < 80
    assert offset[2] <= 120


def test_one_bright_feature_does_not_decide_the_match(pair):
    hm, mm = pair.hm.clone(), pair.mm.clone()
    hm[:, 4:10, 4:10] += 30.0  # a crystal in HM that MM does not have there
    mm[:, 100:106, 20:26] += 30.0  # and a similar one elsewhere in MM
    result = search_2d(
        hm, pair.voxel, mm, pair.voxel, angles=range(-10, 11, 2), clip=4.0
    )
    assert np.abs(position_error(result.candidates[0], pair)[0, :2]).max() < 80
