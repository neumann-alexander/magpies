import numpy as np
import torch

from magpies.depth import depth_profiles, halves_agreement, upper_and_lower
from magpies.geometry import Similarity
from magpies.resample import resample

SHIFTS = np.arange(-240.0, 241.0, 40.0)


def profiles(pair, placement):
    usable = torch.ones(pair.hm.shape[1:], dtype=torch.bool)
    usable[:6], usable[-6:], usable[:, :6], usable[:, -6:] = 0, 0, 0, 0
    halves = upper_and_lower(pair.hm.shape, usable)
    volumes = (pair.hm, pair.voxel, pair.mm, pair.voxel)
    return depth_profiles(*volumes, placement, halves, SHIFTS)


def test_both_halves_peak_at_the_true_depth(pair):
    found = profiles(pair, pair.truth)
    assert found.shape == (2, len(SHIFTS))
    assert np.abs(SHIFTS[found.argmax(1)]).max() <= 40
    assert found.max(1).min() > 0.8


def test_both_halves_point_back_from_a_wrong_depth_and_position(pair):
    wrong = Similarity.from_parameters(translation=(80.0, 0, 160.0)) @ pair.truth
    found = profiles(pair, wrong)
    assert np.abs(SHIFTS[found.argmax(1)] + 160).max() <= 40
    assert found.max(1).min() > 0.8


def test_halves_agreement_drops_if_one_half_comes_from_another_depth(pair):
    usable = torch.ones(pair.hm.shape[1:], dtype=torch.bool)
    usable[:6], usable[-6:], usable[:, :6], usable[:, -6:] = 0, 0, 0, 0
    rest = (pair.voxel, pair.mm, pair.voxel, pair.truth, usable)
    deeper = Similarity.from_parameters(translation=(0, 0, 240.0)) @ pair.truth
    mixed = pair.hm.clone()
    mixed[16:] = resample(pair.mm, pair.voxel, pair.hm.shape, pair.voxel, deeper)[16:]
    assert halves_agreement(pair.hm, *rest) == 1
    assert halves_agreement(mixed, *rest) < 0.8
