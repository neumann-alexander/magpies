import numpy as np
import pytest
import torch

from magpies.tilt_axis import TiltSeries, axis_offset, back_project, moved_axis

VOXEL = 100.0
SIZE = 160


def series(offset, dots=3000, noise=0.2, axis_deg=84.1, seed=0):
    """Images of dots in a thin layer 1500 Å above the middle, with a misplaced axis."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(-7000, 7000, (2, dots))
    z = rng.normal(1500, 100, dots)
    angles = np.arange(-56.0, 65.0, 3.0)
    axis = np.deg2rad(axis_deg)
    drift = rng.normal(0, 300, (len(angles), 2))
    pixel = np.arange(SIZE) - SIZE / 2
    images = []
    for angle, shift in zip(np.deg2rad(angles), drift, strict=True):
        across = x * np.cos(angle) - z * np.sin(angle) + offset
        column = (across * np.cos(axis) - y * np.sin(axis) + shift[0]) / VOXEL
        row = (across * np.sin(axis) + y * np.cos(axis) + shift[1]) / VOXEL
        images.append(
            np.einsum(
                "nr,nc->rc",
                np.exp(-((pixel - row[:, None]) ** 2) / 4),
                np.exp(-((pixel - column[:, None]) ** 2) / 4),
            )
        )
    images = torch.as_tensor(np.array(images), dtype=torch.float32)
    images += noise * torch.randn(images.shape, generator=torch.manual_seed(seed))
    return TiltSeries(images, VOXEL, angles, axis_deg, drift), (x, y, z)


def test_a_dot_is_rebuilt_where_it_was():
    tilts, (x, y, z) = series(0.0, dots=1)
    volume = back_project(tilts, x[:1] + [-800, 0, 800], y[:1], z[:1] + [-800, 0, 800])
    assert np.unravel_index(int(volume.argmax()), volume.shape) == (1, 0, 1)


@pytest.mark.parametrize("offset", [-2000.0, 0.0, 1200.0])
def test_finds_a_misplaced_tilt_axis(offset):
    tilts, _ = series(offset)
    grid = np.arange(-4000, 4000, 100.0)
    found, sharpness = axis_offset(
        tilts, grid, grid, np.arange(-1500, 4500, 200.0), np.arange(-3000, 3001, 200.0)
    )
    assert found == pytest.approx(offset, abs=80)
    assert len(sharpness) == 31


def test_moved_axis_gives_the_shifts_that_undo_the_error():
    wrong, (x, y, z) = series(1200.0, dots=1, noise=0.0)
    right, _ = series(0.0, dots=1, noise=0.0)
    corrected = moved_axis(wrong, 1200.0)
    at = (x[:1] + [-800, 0, 800], y[:1], z[:1] + [-800, 0, 800])
    torch.testing.assert_close(
        back_project(corrected, *at), back_project(right, *at), atol=0.3, rtol=0.1
    )
