import numpy as np
import pytest
import torch

from magpies.geometry import Similarity
from magpies.synthetic import (
    NoiseModel,
    cut_stand_in,
    extract_structure,
    measure_degradation,
    scramble_phases,
    wedge_mask,
)

VOXEL = (40.0, 40.0, 40.0)


def correlation(a, b):
    return float(torch.corrcoef(torch.stack([a.ravel(), b.ravel()]))[0, 1])


@pytest.fixture(scope="module")
def noisy_ball():
    noise = torch.randn(32, 96, 96, generator=torch.Generator().manual_seed(0))
    z, y, x = torch.meshgrid(
        torch.arange(32), torch.arange(96), torch.arange(96), indexing="ij"
    )
    radius = ((z - 16.0) ** 2 + (y - 60) ** 2 + (x - 60) ** 2).sqrt()
    return noise + 6.0 * ((radius - 10).abs() < 1.5), noise


def test_structure_is_kept_and_noise_removed(noisy_ball):
    volume, noise = noisy_ball
    clean = extract_structure(volume)
    assert clean[:, :30, :30].std() < 0.1 * noise.std()
    assert clean[12:20, 48:72, 48:72].std() > 0.5 * volume[12:20, 48:72, 48:72].std()


def test_simulated_noise_matches_strength_but_is_independent(noisy_ball):
    _, noise = noisy_ball
    model = NoiseModel.from_background(3.0 * noise, VOXEL, block=32)
    first = model.sample((32, 64, 64), VOXEL, torch.Generator().manual_seed(1))
    second = model.sample((32, 64, 64), VOXEL, torch.Generator().manual_seed(2))
    assert first.std() == pytest.approx(3.0, rel=0.1)
    assert abs(correlation(first, second)) < 0.02
    assert abs(correlation(first, noise[:, :64, :64])) < 0.02


def test_wedge_keeps_in_plane_and_drops_depth_frequencies():
    mask = wedge_mask((32, 32, 32), VOXEL, (-56.0, 64.0))
    assert mask[0, 0, 5] == 1
    assert mask[5, 0, 0] == 0
    assert mask[0, 5, 0] == 1
    # 60 degrees is inside the range on one side only
    assert mask[-7, 0, 4] == 1
    assert mask[7, 0, 4] == 0


def test_stand_in_shows_the_structure_at_the_known_transform(pair):
    centre = np.array([1020.0, 1020.0, 620.0])
    truth = Similarity.from_parameters(
        scale=0.98, rotation_deg=(1, 2, 3), centre=centre, translation=(1500, 1300, 300)
    )
    hm = cut_stand_in(pair.mm, VOXEL, truth, (64, 104, 104), (20.0, 20.0, 20.0))
    assert hm.shape == (64, 104, 104)
    x, y, z = truth.apply([[50 * 20.0, 40 * 20.0, 30 * 20.0]])[0] / 40.0
    corner = pair.mm[int(z) : int(z) + 2, int(y) : int(y) + 2, int(x) : int(x) + 2]
    margin = 0.5
    assert corner.min() - margin < hm[30, 40, 50] < corner.max() + margin


def test_phase_scrambling_destroys_structure_but_keeps_the_spectrum(pair):
    scrambled = scramble_phases(pair.hm, torch.Generator().manual_seed(0))
    assert abs(correlation(scrambled, pair.hm)) < 0.1
    assert scrambled.std() == pytest.approx(float(pair.hm.std()), rel=0.05)


@pytest.fixture(scope="module")
def degraded_pairs():
    """Clean textures, and copies at 40 % strength with noise of strength 2 added."""
    generator = torch.Generator().manual_seed(3)
    clean = [torch.randn(32, 64, 64, generator=generator) for _ in range(4)]
    noise = [2.0 * torch.randn(32, 64, 64, generator=generator) for _ in range(4)]
    return [(c, 0.4 * c + n) for c, n in zip(clean, noise, strict=True)]


def test_degradation_recovers_the_loss_of_signal_and_the_noise(degraded_pairs):
    measured = measure_degradation(degraded_pairs, VOXEL, block=32)
    # The innermost shells hold too few frequencies for a precise gain.
    assert measured.gain[:, 2:].mean() == pytest.approx(0.4, abs=0.02)
    drawn = measured.noise.sample((32, 64, 64), VOXEL, torch.Generator().manual_seed(1))
    assert drawn.std() == pytest.approx(2.0, rel=0.1)


def test_degraded_volume_is_as_similar_to_the_clean_one_as_the_real_one(
    degraded_pairs,
):
    clean, real = degraded_pairs[0]
    measured = measure_degradation(degraded_pairs, VOXEL, block=32)
    made = measured.apply(clean, torch.Generator().manual_seed(9))
    assert correlation(made, clean) == pytest.approx(correlation(real, clean), abs=0.04)
    assert abs(correlation(made - 0.4 * clean, real - 0.4 * clean)) < 0.05


def test_degradation_notices_that_only_depth_detail_is_lost(degraded_pairs):
    def flatten(volume):
        return volume.mean(0, keepdim=True).expand(volume.shape)

    pairs = [(clean, flatten(clean)) for clean, _ in degraded_pairs]
    measured = measure_degradation(pairs, VOXEL, block=32)
    clean = degraded_pairs[0][0]
    weakened = measured.weaken(clean)
    assert correlation(weakened.mean(0), clean.mean(0)) > 0.95
    assert (weakened - flatten(weakened)).std() < 0.3 * clean.std()
