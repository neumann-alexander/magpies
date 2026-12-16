"""Build HM/MM pairs with a known answer from a single MM tomogram.

A piece cut straight out of MM would carry the very same noise as MM, and matching
noise with itself is far too easy. So the structure is separated from the noise
first, and each volume of the pair gets its own, independently drawn noise.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import ArrayLike

from magpies.geometry import Similarity
from magpies.preprocess import fourier_resample, frequency_radius
from magpies.resample import crop_to_footprint, resample


def _blur(volume, sigmas):
    """Gaussian blur with one width in voxels per axis [z, y, x], None for no blur."""
    out = volume[None, None]
    for axis, sigma in enumerate(sigmas):
        if sigma is None:
            continue
        radius = min(int(np.ceil(3 * sigma)), volume.shape[axis] - 1)
        line = torch.arange(-radius, radius + 1, device=volume.device)
        kernel = torch.exp(-(line**2) / (2 * sigma**2)).to(volume.dtype)
        shape = [1, 1, 1, 1, 1]
        shape[axis + 2] = -1
        padding = [0] * 6
        padding[2 * (2 - axis)] = padding[2 * (2 - axis) + 1] = radius
        out = F.conv3d(
            F.pad(out, padding, mode="reflect"), (kernel / kernel.sum()).reshape(shape)
        )
    return out[0, 0]


def extract_structure(
    volume: torch.Tensor,
    widths: tuple[float, ...] = (1, 2, 4),
    depths: tuple[float, ...] = (12, 4),
    strictness: float = 2.5,
) -> torch.Tensor:
    """Keep what stands out from the noise, set the rest to almost zero.

    The volume is split into detail bands, and each band into parts that persist
    over many, some and few depth slices: membranes that are too faint for a single
    slice show up once averaged over depth. In each part, a place is kept as far as
    its local power exceeds strictness times the typical power of its depth slice.
    """
    structure = torch.zeros_like(volume)
    finer = volume
    for width in widths:
        coarser = _blur(volume, (width,) * 3)
        rest = finer - coarser
        finer = coarser
        for depth in (*depths, None):
            part = rest if depth is None else _blur(rest, (depth, None, None))
            rest = rest - part
            power = _blur(part**2, (depth or 4 * width, 2 * width, 2 * width))
            noise = power.flatten(1).median(1).values[:, None, None]
            structure += part * (1 - strictness * noise / power).clamp(min=0)
    return structure


@dataclass(frozen=True)
class NoiseModel:
    """Strength of the background noise per 3D spatial frequency.

    amplitude is a cube with frequency zero in the middle, for voxels of voxel_size.
    It includes the missing wedge, because the wedge is empty in the background too.
    """

    amplitude: torch.Tensor
    voxel_size: np.ndarray

    @classmethod
    def from_background(
        cls, volume: torch.Tensor, voxel_size: ArrayLike, block: int = 64
    ) -> "NoiseModel":
        """Average the power spectra of the calmer half of all blocks."""
        blocks = volume
        for axis in range(3):
            blocks = blocks.unfold(axis, block, block)
        blocks = blocks.reshape(-1, block, block, block)
        calm = blocks[blocks.flatten(1).var(1).argsort()[: (len(blocks) + 1) // 2]]
        line = torch.hann_window(block, device=volume.device)
        window = line[:, None, None] * line[None, :, None] * line
        calm = (calm - calm.mean((1, 2, 3), keepdim=True)) * window
        power = (torch.fft.fftn(calm, dim=(1, 2, 3)).abs() ** 2).mean(0)
        amplitude = torch.fft.fftshift((power / (window**2).sum()).sqrt())
        return cls(amplitude, np.asarray(voxel_size, dtype=float))

    def sample(
        self,
        shape: tuple[int, int, int],
        voxel_size: ArrayLike,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Draw new noise; finer voxels hold no noise beyond the original detail."""
        device = self.amplitude.device
        voxel_size = np.asarray(voxel_size, dtype=float)
        block = self.amplitude.shape[0]
        lines = []
        for axis, size in enumerate(shape):
            function = torch.fft.rfftfreq if axis == 2 else torch.fft.fftfreq
            step = self.voxel_size[2 - axis] / voxel_size[2 - axis]
            index = function(size, device=device) * step * block + block // 2
            lines.append((2 * index + 1) / block - 1)
        grid = torch.stack(torch.meshgrid(*lines, indexing="ij")[::-1], -1)
        weight = F.grid_sample(
            self.amplitude[None, None], grid[None], align_corners=False
        )[0, 0]
        white = torch.randn(shape, generator=generator, device=device)
        gain = float(np.sqrt(np.prod(self.voxel_size / voxel_size)))
        return torch.fft.irfftn(torch.fft.rfftn(white) * weight * gain, s=shape)


@dataclass(frozen=True)
class Degradation:
    """What turns a clean volume into one like the real one: weaker detail plus noise.

    gain: factor for the signal as [depth frequency, in-plane frequency], both in equal
    steps from zero to the highest frequency along an axis, for voxels of
    noise.voxel_size. Detail in depth suffers more than detail in xy.
    """

    gain: torch.Tensor
    noise: NoiseModel

    def weaken(self, volume: torch.Tensor) -> torch.Tensor:
        """Apply the gain only."""
        voxel_size, device = self.noise.voxel_size, volume.device
        line = torch.fft.fftfreq(volume.shape[0], device=device).abs() * 2
        in_plane = frequency_radius(volume.shape[1:], voxel_size[:2], device)
        in_plane = in_plane * 2 * voxel_size[0]
        depths, widths = self.gain.shape
        # Positions from -1 to 1 for the first and last entries of the gain table.
        across = (in_plane * widths - 0.5) / (widths - 1) * 2 - 1
        along = line * 2 - 1
        spread = (len(along), *across.shape)
        grid = torch.stack(
            [across.expand(spread), along[:, None, None].expand(spread)], -1
        )
        weight = F.grid_sample(
            self.gain[None, None],
            grid.reshape(1, len(along), -1, 2),
            padding_mode="border",
            align_corners=True,
        ).reshape(spread)
        return torch.fft.irfftn(torch.fft.rfftn(volume) * weight, s=volume.shape)

    def apply(self, volume: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """Weaken the volume and add newly drawn noise."""
        voxel_size = self.noise.voxel_size
        return self.weaken(volume) + self.noise.sample(
            volume.shape, voxel_size, generator
        )


def measure_degradation(
    pairs: Iterable[tuple[torch.Tensor, torch.Tensor]],
    voxel_size: ArrayLike,
    block: int = 64,
) -> Degradation:
    """Compare clean volumes with real ones of the same place, voxel by voxel.

    pairs: (clean, real) volumes on the same grid. Whatever the real volume shows
    beyond a weakened copy of the clean one counts as noise.
    """

    def blocks(volume):
        for axis in range(3):
            volume = volume.unfold(axis, block, block)
        return volume.reshape(-1, block, block, block)

    clean, real = (
        torch.cat([blocks(v) for v in side]) for side in zip(*pairs, strict=True)
    )
    line = torch.hann_window(block, device=clean.device)
    window = line[:, None, None] * line[None, :, None] * line

    def spectrum(volumes):
        centred = volumes - volumes.mean((1, 2, 3), keepdim=True)
        return torch.fft.fftn(centred * window, dim=(1, 2, 3))

    clean, real = spectrum(clean), spectrum(real)
    depths, widths = block // 2 + 1, block // 4
    line = torch.fft.fftfreq(block, device=clean.device) * 2
    in_plane = torch.hypot(line[:, None], line[None]) * widths
    shell = in_plane.long().clamp(max=widths - 1)
    level = (line.abs() * (depths - 1)).round().long()
    entry = level[:, None, None] * widths + shell

    def per_entry(values):
        flat = values.sum(0).ravel()
        total = torch.zeros(depths * widths, device=flat.device)
        return total.index_add(0, entry.ravel(), flat)

    shared = per_entry((clean.conj() * real).real)
    gain = (shared / per_entry(clean.abs() ** 2)).clamp(min=0)
    power = ((real - gain[entry] * clean).abs() ** 2).mean(0)
    amplitude = torch.fft.fftshift((power / (window**2).sum()).sqrt())
    noise = NoiseModel(amplitude, np.asarray(voxel_size, dtype=float))
    return Degradation(gain.reshape(depths, widths), noise)


def wedge_mask(
    shape: tuple[int, int, int],
    voxel_size: ArrayLike,
    tilt_range: tuple[float, float],
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """1 for rfftn coefficients that a tilt series about y measures, else 0."""
    voxel_size = np.asarray(voxel_size, dtype=float)
    kz = torch.fft.fftfreq(shape[0], voxel_size[2], device=device)[:, None]
    kx = torch.fft.rfftfreq(shape[2], voxel_size[0], device=device)[None]
    low, high = (np.tan(np.deg2rad(angle)) for angle in tilt_range)
    measured = (-kz >= low * kx) & (-kz <= high * kx)
    return measured.float()[:, None, :].expand(-1, shape[1], -1)


def cut_stand_in(
    structure: torch.Tensor,
    voxel_size: ArrayLike,
    truth: Similarity,
    hm_shape: tuple[int, int, int],
    hm_voxel: ArrayLike,
) -> torch.Tensor:
    """The HM volume that truth would place inside structure, without noise."""
    voxel_size = np.asarray(voxel_size, dtype=float)
    crop, offset = crop_to_footprint(
        structure, voxel_size, truth, hm_shape, hm_voxel, margin=400.0
    )
    fine, fine_voxel = fourier_resample(crop, voxel_size, voxel_size.mean() / 2)
    to_crop = Similarity.from_parameters(translation=-offset)
    return resample(fine, fine_voxel, hm_shape, hm_voxel, to_crop @ truth)


def scramble_phases(volume: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Destroy all structure but keep the strength of every frequency.

    Serves as a null control: no genuine match exists for the result.
    """
    white = torch.randn(volume.shape, generator=generator, device=volume.device)
    phases = torch.fft.rfftn(white)
    spectrum = torch.fft.rfftn(volume).abs() * phases / phases.abs()
    return torch.fft.irfftn(spectrum, s=volume.shape)
