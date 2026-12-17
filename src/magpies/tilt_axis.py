"""Find how far the tilt axis of a tilt series is misplaced.

Tilt alignment moves the images so that they fit each other, but may leave all of them
off by the same distance across the tilt axis. Every feature is then rebuilt as an arc
of a circle with that radius instead of a point. Moving the axis until the sample is
sharpest gives the distance.

Positions are in Å from the centre of the volume, with the geometry of WARP: the tilt
axis is y, and image shifts are the ones WARP stores as AxisOffsetX and AxisOffsetY.
"""

from dataclasses import dataclass, replace

import numpy as np
import torch
from numpy.typing import ArrayLike
from scipy.ndimage import gaussian_filter

FINE, COARSE = 1.0, 4.0  # sd in samples of the band whose contrast is measured


@dataclass(frozen=True)
class TiltSeries:
    """images: [tilt, row, column]. shifts: (tilt, 2) along columns and rows, in Å."""

    images: torch.Tensor
    pixel_size: float
    angles_deg: np.ndarray
    axis_deg: float
    shifts: np.ndarray


def moved_axis(series: TiltSeries, offset: float) -> TiltSeries:
    """Add a shift across the tilt axis to all images."""
    axis = np.deg2rad(series.axis_deg)
    across = np.array([np.cos(axis), np.sin(axis)])
    return replace(series, shifts=series.shifts + offset * across)


def back_project(
    series: TiltSeries, x: ArrayLike, y: ArrayLike, z: ArrayLike
) -> torch.Tensor:
    """Weighted back-projection at the given positions, as [z, y, x]."""
    images = _weighted(series)
    device, size = images.device, torch.tensor(images.shape[:0:-1])
    x, y, z = (torch.as_tensor(np.asarray(v, np.float32), device=device)
               for v in (x, y, z))  # fmt: skip
    axis = np.deg2rad(series.axis_deg)
    volume = torch.zeros(len(z), len(y), len(x), device=device)
    for image, angle, shift in zip(
        images, np.deg2rad(series.angles_deg), series.shifts, strict=True
    ):
        across = x * np.cos(angle) - z[:, None] * np.sin(angle)
        column = across[:, None] * np.cos(axis) - y[None, :, None] * np.sin(axis)
        row = across[:, None] * np.sin(axis) + y[None, :, None] * np.cos(axis)
        pixels = [
            (position + float(s)) / series.pixel_size + float(n) / 2
            for position, s, n in zip((column, row), shift, size, strict=True)
        ]
        where = torch.stack(
            [(2 * p + 1) / float(n) - 1 for p, n in zip(pixels, size, strict=True)], -1
        )
        volume += torch.nn.functional.grid_sample(
            image[None, None], where.reshape(1, len(z), -1, 2), align_corners=False
        ).reshape(volume.shape)
    return volume


def axis_offset(
    series: TiltSeries, x: ArrayLike, y: ArrayLike, z: ArrayLike, offsets: ArrayLike
) -> tuple[float, np.ndarray]:
    """The offset to add with moved_axis, and the sharpness at every offset tried.

    x, y and z are evenly spaced and cover part of the sample and some depth around it.
    """
    offsets = np.asarray(offsets, dtype=float)
    sharpness = np.array(
        [
            # x moves along, so that the same part of the sample stays in view.
            _sharpness(back_project(moved_axis(series, o), np.subtract(x, o), y, z))
            for o in offsets
        ]
    )
    best = int(np.clip(sharpness.argmax(), 1, len(offsets) - 2))
    below, peak, above = sharpness[best - 1 : best + 2]
    part = (below - above) / (2 * (below - 2 * peak + above))
    return float(offsets[best] + part * (offsets[1] - offsets[0])), sharpness


def _weighted(series: TiltSeries) -> torch.Tensor:
    """Ramp filter across the tilt axis, without noise finer than the pixels support."""
    images = series.images - series.images.mean((1, 2), keepdim=True)
    images = (images / images.std((1, 2), keepdim=True)).clamp(-4, 4)
    rows, columns = images.shape[1:]
    along_rows = torch.fft.fftfreq(rows, device=images.device)[:, None]
    along_columns = torch.fft.fftfreq(columns, device=images.device)[None]
    axis = np.deg2rad(series.axis_deg)
    ramp = (along_columns * np.cos(axis) + along_rows * np.sin(axis)).abs()
    smooth = torch.exp(-8 * (along_rows**2 + along_columns**2))
    return torch.fft.ifft2(torch.fft.fft2(images) * ramp * smooth).real


def _sharpness(volume: torch.Tensor) -> float:
    """Contrast in the sharpest slice relative to the typical one."""
    volume = volume.cpu().numpy()
    band = gaussian_filter(volume, (0, FINE, FINE))
    band -= gaussian_filter(volume, (0, COARSE, COARSE))
    band = np.clip(band, *np.percentile(band, (1, 99)))  # ice crystals
    contrast = band.std((1, 2))
    return float(contrast.max() / np.median(contrast))
