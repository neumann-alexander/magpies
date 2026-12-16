"""Make HM and MM volumes comparable before matching them."""

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import ArrayLike
from scipy import ndimage

BLOCK = 7  # voxels over which local signal strength is measured
NORMAL_SPREAD = 1.4826  # median absolute deviation to standard deviation


def frequency_radius(
    shape: tuple[int, ...], voxel_size: ArrayLike, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Spatial frequency in 1/Å of every rfftn coefficient."""
    spacing = list(reversed(list(np.asarray(voxel_size, dtype=float))))
    squared = torch.zeros((), device=device)
    for axis, (size, step) in enumerate(zip(shape, spacing, strict=True)):
        last = axis == len(shape) - 1
        line = (torch.fft.rfftfreq if last else torch.fft.fftfreq)(
            size, step, device=device
        )
        squared = squared + line.reshape([-1] + [1] * (len(shape) - axis - 1)) ** 2
    return squared.sqrt()


def fourier_resample(
    volume: torch.Tensor, voxel_size: ArrayLike, target: float
) -> tuple[torch.Tensor, np.ndarray]:
    """Change the voxel size by cropping or padding the Fourier transform.

    Voxel [0, 0, 0] keeps its position. The physical extent is kept, so the voxel
    size comes out close to, not exactly at, the target; the true one is returned.
    """
    voxel_size = np.asarray(voxel_size, dtype=float)
    old = volume.shape
    new = tuple(
        max(1, round(size * step / target))
        for size, step in zip(old, voxel_size[::-1], strict=True)
    )
    spectrum = torch.fft.fftn(volume)
    for axis, (a, b) in enumerate(zip(old, new, strict=True)):
        half = (min(a, b) - 1) // 2  # drops the ambiguous Nyquist coefficient
        out_shape = list(spectrum.shape)
        out_shape[axis] = b
        out = spectrum.new_zeros(out_shape)
        out.narrow(axis, 0, half + 1).copy_(spectrum.narrow(axis, 0, half + 1))
        if half:
            out.narrow(axis, b - half, half).copy_(
                spectrum.narrow(axis, a - half, half)
            )
        spectrum = out
    data = torch.fft.ifftn(spectrum).real * (np.prod(new) / np.prod(old))
    extent = np.array(old[::-1]) * voxel_size
    return data.to(volume.dtype), extent / np.array(new[::-1])


def bandpass(
    volume: torch.Tensor,
    voxel_size: ArrayLike,
    longest: float | None = None,
    shortest: float | None = None,
    pad_depth: bool = False,
) -> torch.Tensor:
    """Keep detail between two wavelengths in Å, with soft edges.

    pad_depth mirrors the volume at its top and bottom first. Without it, the filter
    mixes them with each other, which matters for thin volumes.
    """
    if pad_depth:
        depth = volume.shape[0]
        # The filter fades out within four of its longest wavelengths.
        reach = 4 * max(longest or 0, shortest or 0) / np.asarray(voxel_size)[2]
        extra = min(depth - 1, int(np.ceil(reach)))
        above, below = volume[1 : extra + 1], volume[depth - 1 - extra : -1]
        mirrored = torch.cat([above.flip(0), volume, below.flip(0)])
        return bandpass(mirrored, voxel_size, longest, shortest)[extra : extra + depth]
    radius = frequency_radius(volume.shape, voxel_size, volume.device)

    def rise(cutoff):  # 0 below the cutoff frequency, 1 above, over +-15 %
        position = ((radius * cutoff - 0.85) / 0.3).clamp(0, 1)
        return 0.5 - 0.5 * torch.cos(torch.pi * position)

    weight = torch.ones_like(radius)
    if longest is not None:
        weight = weight * rise(longest)
    if shortest is not None:
        weight = weight * (1 - rise(shortest))
    return torch.fft.irfftn(torch.fft.rfftn(volume) * weight, s=volume.shape)


def whiten(volume: torch.Tensor, smoothing: int = 9) -> torch.Tensor:
    """Give all in-plane frequencies equal weight.

    Noise in a tomogram is grainy: a few frequencies dominate and neighbouring
    voxels rise and fall together, which produces high chance correlations. Every
    slice is divided by the smoothed spectrum of the depth projection. Frequencies
    that hold (almost) nothing are left alone.
    """
    image = volume.mean(0)
    rows, columns = (
        torch.hann_window(n, dtype=volume.dtype, device=volume.device)
        for n in image.shape
    )
    power = torch.fft.fft2(image * rows[:, None] * columns).abs() ** 2
    width = max(3, min(image.shape) // smoothing // 2 * 2 + 1)
    padded = F.pad(
        torch.fft.fftshift(power)[None, None], [width // 2] * 4, mode="circular"
    )
    smooth = torch.fft.ifftshift(F.avg_pool2d(padded, width, stride=1)[0, 0])
    amplitude = smooth.sqrt()
    amplitude = amplitude.clamp(min=0.03 * amplitude.max())
    return torch.fft.ifft2(torch.fft.fft2(volume) / amplitude).real


def clip_outliers(volume: torch.Tensor, limit: float) -> torch.Tensor:
    """Limit values to a number of robust standard deviations around the median."""
    middle = volume.median()
    spread = NORMAL_SPREAD * (volume - middle).abs().median()
    return volume.clamp(middle - limit * spread, middle + limit * spread)


def local_strength(volume: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """Root mean square over depth and a small in-plane block, as a [y, x] map."""
    power = (volume**2).mean(0)[None, None]
    padded = F.pad(power, [block // 2] * 4, mode="replicate")
    return F.avg_pool2d(padded, block, stride=1)[0, 0].sqrt()


def _to_numpy(mask: torch.Tensor) -> np.ndarray:
    return mask.cpu().numpy()


def coverage_mask(volume: torch.Tensor, fraction: float = 0.5) -> torch.Tensor:
    """[y, x] map of where the tomogram holds data, trimmed by a small border."""
    strength = local_strength(volume)
    covered = _to_numpy(strength > fraction * strength.median())
    trimmed = ndimage.binary_erosion(covered, iterations=BLOCK, border_value=1)
    return torch.as_tensor(trimmed, device=volume.device)


def ice_mask(volume: torch.Tensor, threshold: float = 2.0) -> torch.Tensor:
    """[y, x] map of strongly scattering contamination, interiors filled."""
    strength = local_strength(volume)
    strong = _to_numpy(strength > threshold * strength.median())
    strong = ndimage.binary_opening(strong, iterations=2)
    filled = ndimage.binary_fill_holes(ndimage.binary_closing(strong, iterations=3))
    return torch.as_tensor(filled | strong, device=volume.device)
