import numpy as np
import pytest
import torch

from magpies.preprocess import (
    bandpass,
    clip_outliers,
    coverage_mask,
    fourier_resample,
    ice_mask,
    whiten,
)


def wave(shape, voxel, wavelength, axis):
    index = torch.arange(shape[axis], dtype=torch.float32)
    view = [1] * len(shape)
    view[axis] = -1
    line = torch.cos(2 * torch.pi * index * voxel / wavelength)
    return line.reshape(view).expand(shape).clone()


def test_resampling_keeps_positions_and_amplitudes():
    fine = wave((32, 48, 64), voxel=10.0, wavelength=160.0, axis=2)
    coarse, voxel = fourier_resample(fine, (10.0, 10.0, 10.0), 20.0)
    assert coarse.shape == (16, 24, 32)
    np.testing.assert_allclose(voxel, (20.0, 20.0, 20.0))
    expected = wave((16, 24, 32), voxel=20.0, wavelength=160.0, axis=2)
    torch.testing.assert_close(coarse, expected, atol=1e-5, rtol=0)


def test_resampling_reports_the_voxel_size_it_achieved():
    volume = torch.zeros(10, 20, 33)
    coarse, voxel = fourier_resample(volume, (10.0, 10.0, 10.0), 20.0)
    extent = np.array(coarse.shape[::-1]) * voxel
    np.testing.assert_allclose(extent, (330.0, 200.0, 100.0))


def test_resampling_removes_detail_the_coarse_grid_cannot_hold():
    fine = wave((32, 32, 64), voxel=10.0, wavelength=32.0, axis=2)
    coarse, _ = fourier_resample(fine, (10.0, 10.0, 10.0), 20.0)
    assert coarse.abs().max() < 1e-5


def test_bandpass_keeps_the_band_and_removes_the_rest():
    shape, voxel = (64, 64), (10.0, 10.0)
    inside = wave(shape, 10.0, 128.0, axis=1)
    too_fine = wave(shape, 10.0, 25.6, axis=1)
    too_coarse = wave(shape, 10.0, 640.0, axis=1)
    kept = bandpass(inside + too_fine + too_coarse + 5, voxel, longest=300, shortest=60)
    torch.testing.assert_close(kept, inside, atol=1e-2, rtol=0)


def test_clipping_limits_outliers_by_the_typical_spread():
    data = torch.randn(10_000, generator=torch.Generator().manual_seed(0))
    data[0] = 1000.0
    clipped = clip_outliers(data, 4.0)
    assert clipped.max() == pytest.approx(4.0, rel=0.05)


def test_coverage_mask_excludes_areas_without_data():
    volume = torch.randn(8, 100, 100, generator=torch.Generator().manual_seed(0))
    volume[:, :, :30] *= 0.01
    mask = coverage_mask(volume)
    assert not mask[:, :25].any()
    assert mask[:, 45:].all()


def test_ice_mask_covers_the_crystal_and_spares_the_rest():
    volume = torch.randn(8, 120, 120, generator=torch.Generator().manual_seed(0))
    y, x = torch.meshgrid(torch.arange(120), torch.arange(120), indexing="ij")
    radius = torch.hypot(y - 60.0, x - 60.0)
    volume[:, (radius > 15) & (radius < 19)] += 12.0
    mask = ice_mask(volume)
    assert mask[radius < 19].all()
    assert mask[radius > 40].float().mean() < 0.02


def test_whitening_gives_every_in_plane_frequency_the_same_weight():
    noise = torch.randn(4, 128, 128, generator=torch.Generator().manual_seed(0))
    smooth = (
        torch.stack([bandpass(n, (10.0, 10.0), shortest=60) for n in noise])
        + 0.2 * noise
    )
    flat = whiten(smooth)
    power = torch.fft.fft2(flat).abs().square().mean(0)
    coarse, fine = power[0, 2:10].mean(), power[0, 40:60].mean()
    assert 0.5 < coarse / fine < 2
    before = torch.fft.fft2(smooth).abs().square().mean(0)
    assert before[0, 2:10].mean() / before[0, 40:60].mean() > 10


def test_whitening_does_not_amplify_empty_frequencies():
    noise = torch.randn(4, 128, 128, generator=torch.Generator().manual_seed(0))
    smooth = torch.stack([bandpass(n, (10.0, 10.0), shortest=60) for n in noise])
    power = torch.fft.fft2(whiten(smooth)).abs().square().mean(0)
    assert power[0, 60] < 1e-3 * power[0, 2:10].mean()


def test_filtering_does_not_wrap_around_top_and_bottom():
    volume = torch.zeros(20, 32, 32)
    volume[0, 16, 16] = 1.0
    plain = bandpass(volume, (40.0,) * 3, shortest=240)
    padded = bandpass(volume, (40.0,) * 3, shortest=240, pad_depth=True)
    assert plain[-1].abs().max() > 0.1 * plain[0].max()
    assert padded[-1].abs().max() < 0.02 * padded[0].max()
    assert padded.shape == volume.shape


def test_short_depth_padding_filters_a_deep_volume_like_full_mirroring():
    ramp = torch.linspace(0, 3, 200)[:, None, None]
    generator = torch.Generator().manual_seed(0)
    volume = torch.randn(200, 32, 32, generator=generator) + ramp
    mirrored = torch.cat([volume[1:].flip(0), volume, volume[:-1].flip(0)])
    expected = bandpass(mirrored, (40.0,) * 3, 800, 120)[199:399]
    padded = bandpass(volume, (40.0,) * 3, 800, 120, pad_depth=True)
    assert (padded - expected).abs().max() < 0.02 * expected.std()
