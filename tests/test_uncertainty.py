import numpy as np
import pytest
import torch

from magpies.evaluation import registration_error
from magpies.geometry import Similarity
from magpies.refine import LEVELS, Expectation, refine
from magpies.resample import volume_centre
from magpies.uncertainty import placement_uncertainty


def noisy(volume, strength, seed):
    generator = torch.Generator().manual_seed(seed)
    return volume + strength * torch.randn(volume.shape, generator=generator)


def estimate(pair, hm, placement, **options):
    return placement_uncertainty(
        hm, pair.voxel, pair.mm, pair.voxel, placement, torch.ones_like(hm), **options
    )


def test_more_noise_gives_a_larger_uncertainty(pair):
    little, much = (
        estimate(pair, noisy(pair.hm, strength, 1), pair.truth)
        for strength in (0.5, 4.0)
    )
    assert much.in_plane > 2 * little.in_plane
    assert much.depth > 2 * little.depth


@pytest.mark.slow
def test_uncertainty_matches_the_true_errors(pair):
    """Nine in ten errors should stay below it, without it being far too large."""
    errors, estimates = [], []
    for seed in range(12):
        hm = noisy(pair.hm, 3.0, 10 + seed)
        found = refine(
            hm,
            pair.voxel,
            pair.mm,
            pair.voxel,
            pair.truth,
            levels=LEVELS[1:],
            expectation=Expectation(),
        ).transform
        error = registration_error(found, pair.truth, hm.shape, pair.voxel)
        errors.append((error.in_plane, error.depth))
        result = estimate(pair, hm, found, expectation=Expectation())
        estimates.append((result.in_plane, result.depth))
    typical = np.percentile(errors, 90, axis=0) / np.median(estimates, axis=0)
    assert typical == pytest.approx(1.0, abs=0.5)


def test_expected_geometry_makes_the_placement_more_certain(pair):
    hm = noisy(pair.hm, 4.0, 2)
    without = estimate(pair, hm, pair.truth)
    with_it = estimate(pair, hm, pair.truth, expectation=Expectation(0.01, 0.0001))
    assert with_it.depth < without.depth


def test_a_place_that_is_not_a_maximum_has_no_finite_uncertainty(pair):
    away = Similarity.from_parameters(translation=(300, 300, 0)) @ pair.truth
    assert estimate(pair, pair.hm, away).in_plane == np.inf


def test_distorted_outer_layers_of_mm_do_not_matter(pair):
    """Filtering spoils MM near its faces, where HM may reach past them."""
    hm = noisy(pair.hm, 1.0, 3)
    middle = round(
        float(pair.truth.apply([volume_centre(hm.shape, pair.voxel)])[0][2] / 40)
    )
    cut = pair.mm[middle:]
    spoiled = cut.clone()
    spoiled[:2] = noisy(torch.zeros_like(cut[:2]), 3 * float(cut.std()), 4)
    truth = Similarity.from_parameters(translation=(0, 0, -40.0 * middle)) @ pair.truth
    clean, dirty = (
        placement_uncertainty(
            hm, pair.voxel, mm, pair.voxel, truth, torch.ones_like(hm)
        )
        for mm in (cut, spoiled)
    )
    assert np.isfinite(dirty.depth)
    assert dirty.depth == pytest.approx(clean.depth, rel=0.3)
