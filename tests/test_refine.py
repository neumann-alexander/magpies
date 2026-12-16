import numpy as np
import pytest
import torch

from magpies.evaluation import registration_error
from magpies.geometry import Similarity
from magpies.refine import Expectation, refine


@pytest.mark.parametrize("sign", [1, -1])
def test_refinement_recovers_all_seven_parameters(pair, sign):
    start = (
        Similarity.from_parameters(
            scale=1 - 0.01 * sign,
            rotation_deg=(1.0 * sign, 1.0, -1.0 * sign),
            translation=(50.0, -40.0 * sign, 40.0),
            centre=pair.truth.apply([pair.centre])[0],
        )
        @ pair.truth
    )
    before = registration_error(start, pair.truth, pair.hm.shape, pair.voxel)
    result = refine(pair.hm, pair.voxel, pair.mm, pair.voxel, start)
    after = registration_error(result.transform, pair.truth, pair.hm.shape, pair.voxel)
    assert before.mean > 50
    assert after.p95 < 4.0  # a tenth of a voxel
    assert result.transform.scale == pytest.approx(pair.truth.scale, abs=1e-3)
    assert result.score > 0.8


@pytest.mark.slow
def test_unrelated_volumes_do_not_break_the_optimiser(pair):
    for seed in range(4):
        generator = torch.Generator().manual_seed(seed)
        other = torch.randn(pair.hm.shape, generator=generator)
        corner = Similarity.from_parameters(translation=(2900.0, 2900.0, 700.0))
        result = refine(other, pair.voxel, pair.mm, pair.voxel, corner)
        assert np.isfinite(result.score)
        assert result.transform.scale == pytest.approx(1.0, abs=0.041)


def test_without_signal_the_expected_geometry_wins(pair):
    generator = torch.Generator().manual_seed(3)
    other = torch.randn(pair.hm.shape, generator=generator)
    start = Similarity.from_parameters(translation=(1500.0, 1500.0, 300.0))
    strict = Expectation(tilt_deg=0.1, scale=0.001)
    result = refine(
        other, pair.voxel, pair.mm, pair.voxel, start, expectation=strict
    ).transform
    tilt = np.degrees(np.arccos(result.matrix[2, 2] / result.scale))
    assert tilt < 0.5
    assert result.scale == pytest.approx(1.0, abs=0.005)


def test_expectation_hardly_matters_with_clear_signal(pair):
    result = refine(
        pair.hm, pair.voxel, pair.mm, pair.voxel, pair.truth, expectation=Expectation()
    )
    error = registration_error(result.transform, pair.truth, pair.hm.shape, pair.voxel)
    assert error.p95 < 4.0


def test_projections_agree_with_the_volumes_on_a_clean_match(pair):
    start = Similarity.from_parameters(translation=(60.0, -40.0, 50.0)) @ pair.truth
    result = refine(
        pair.hm,
        pair.voxel,
        pair.mm,
        pair.voxel,
        start,
        expectation=Expectation(tilt_deg=5.0),
        projection_weight=1.0,
    )
    error = registration_error(result.transform, pair.truth, pair.hm.shape, pair.voxel)
    assert error.p95 < 6.0
    assert result.loss < result.evidence < 0
