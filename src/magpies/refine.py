"""Polish a placement by optimising rotation, position and scale together."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import ArrayLike

from magpies.geometry import Similarity
from magpies.preprocess import bandpass, fourier_resample
from magpies.resample import (
    crop_to_footprint,
    grid_normalisation,
    index_scaling,
    volume_centre,
)


@dataclass(frozen=True)
class Level:
    """One step from coarse to fine.

    shortest: finest wavelength kept, in Å. upsample: factor by which MM is
    interpolated first; it removes the pull of linear interpolation towards
    positions between voxels.
    """

    shortest: float | None
    upsample: int = 1


MAX_GROWTH = 0.04  # largest scale change allowed, relative to the start
MIN_OVERLAP = 0.3  # of the HM volume; less is not a placement worth scoring
LEVELS = (Level(480.0), Level(240.0), Level(None, upsample=2))


@dataclass(frozen=True)
class Expectation:
    """How far tilt and scale usually stray from zero tilt and scale one.

    Standard deviations. They matter only where the images say little, as thin
    volumes do about tilt. independent: share of voxels that carry independent
    information; filtering and the missing wedge make it much smaller than one.
    """

    tilt_deg: float = 2.0
    scale: float = 0.03
    independent: float = 0.1

    def penalty(self, matrix: torch.Tensor) -> torch.Tensor:
        """Half the squared distance from the expected geometry, in sigmas."""
        scale = torch.linalg.det(matrix[:3, :3]) ** (1 / 3)
        tilt = matrix[:2, 2] / scale / np.deg2rad(self.tilt_deg)
        return ((tilt**2).sum() + ((scale - 1) / self.scale) ** 2) / 2


@dataclass(frozen=True)
class RefinementResult:
    """score is the correlation of the volumes, evidence what it contributes to loss.

    loss also counts the projections and the expectation. Lower is better for both.
    """

    transform: Similarity
    score: float
    loss: float
    evidence: float


def move(parameters, pivot, reach):
    """4x4 matrix of a small rotation, scaling and shift about pivot.

    All seven parameters are in Å of movement at distance reach from the pivot.
    """
    turn, shift, growth = parameters[:3] / reach, parameters[3:6], parameters[6]
    growth = MAX_GROWTH * torch.tanh(growth / reach / MAX_GROWTH)
    zero = torch.zeros_like(growth)
    skew = torch.stack(
        [zero, -turn[2], turn[1], turn[2], zero, -turn[0], -turn[1], turn[0], zero]
    ).reshape(3, 3)
    linear = torch.linalg.matrix_exp(skew) * torch.exp(growth)
    matrix = torch.eye(4, dtype=parameters.dtype, device=parameters.device)
    matrix[:3, :3] = linear
    matrix[:3, 3] = pivot + shift - linear @ pivot
    return matrix


def weighted_correlation(a, b, weight):
    """Normalised correlation of two volumes where weight is above zero.

    Summed in double precision: the optimiser stops early on rounding noise.
    """
    a, b, weight = a.double(), b.double(), weight.double()
    total = weight.sum()
    a = a - (a * weight).sum() / total
    b = b - (b * weight).sum() / total
    covariance = (a * b * weight).sum()
    return covariance / ((a * a * weight).sum() * (b * b * weight).sum()).sqrt()


def projected(volume, weight):
    """Mean over depth where weight is above zero, as a [y, x] image."""
    return (volume * weight).sum(0) / weight.sum(0).clamp(min=1)


def flat_correlation(a, b, weight):
    """Correlation of the depth projections, where most of the depth is covered."""
    depth = weight.sum(0)
    covered = (depth > depth.max() / 2).to(a.dtype)
    return weighted_correlation(projected(a, weight), projected(b, weight), covered)


def without_border(weight, voxel_size, widths):
    """Zero the weight close to the volume faces; widths in Å along z, y, x."""
    trimmed = torch.zeros_like(weight)
    inner = []
    for size, voxel, width in zip(weight.shape, voxel_size[::-1], widths, strict=True):
        border = min(int(np.ceil(width / voxel)), size // 4)
        inner.append(slice(border, size - border))
    trimmed[tuple(inner)] = weight[tuple(inner)]
    return trimmed


def refine(
    hm: torch.Tensor,
    hm_voxel: ArrayLike,
    mm: torch.Tensor,
    mm_voxel: ArrayLike,
    start: Similarity,
    *,
    hm_mask: torch.Tensor | None = None,
    mm_mask: torch.Tensor | None = None,
    levels: tuple[Level, ...] = LEVELS,
    expectation: Expectation | None = None,
    border: float = 0.0,
    projection_weight: float = 0.0,
    margin: float = 800.0,
    max_iterations: int = 40,
) -> RefinementResult:
    """Maximise the masked correlation over seven parameters, coarse to fine.

    Masks are [y, x] maps of usable area. border: width in Å along the HM sides
    (not top and bottom) that is left out because earlier filtering distorted it.
    projection_weight: how much the depth projections count next to the volumes. They
    are unaffected by the missing wedge, and keep the fit from sliding sideways along
    a strong slanted membrane while the depth changes.
    """
    hm_voxel, mm_voxel = np.asarray(hm_voxel), np.asarray(mm_voxel)
    device = hm.device
    weight = torch.ones_like(hm)
    if hm_mask is not None:
        weight = weight * hm_mask
    if mm_mask is None:
        mm_mask = torch.ones_like(mm[0])
    crop, offset = crop_to_footprint(mm, mm_voxel, start, hm.shape, hm_voxel, margin)
    mask_crop, _ = crop_to_footprint(
        mm_mask.to(mm.dtype).expand(mm.shape),
        mm_voxel,
        start,
        hm.shape,
        hm_voxel,
        margin,
    )
    centre = volume_centre(hm.shape, hm_voxel)
    pivot = torch.as_tensor(start.apply([centre])[0], dtype=torch.float64)
    reach = float(np.linalg.norm(centre[:2]))
    parameters = torch.zeros(7, dtype=torch.float64, requires_grad=True)
    from_hm_grid = torch.as_tensor(
        start.matrix
        @ index_scaling(hm_voxel)
        @ np.linalg.inv(grid_normalisation(hm.shape))
    )
    to_crop = np.eye(4)
    to_crop[:3, 3] = -offset

    def sampling_matrix(shape, voxel):
        to_grid = (
            grid_normalisation(shape) @ np.linalg.inv(index_scaling(voxel)) @ to_crop
        )
        return torch.as_tensor(to_grid) @ move(parameters, pivot, reach) @ from_hm_grid

    def sample(volume, voxel):
        theta = sampling_matrix(volume.shape, voxel)[:3].to(device, hm.dtype)
        grid = F.affine_grid(theta[None], (1, 1, *hm.shape), align_corners=False)
        return F.grid_sample(volume[None, None], grid, align_corners=False)[0, 0]

    start_matrix = torch.as_tensor(start.matrix)
    score = loss = evidence = 0.0
    for level in levels:
        fixed = bandpass(hm, hm_voxel, shortest=level.shortest, pad_depth=True)
        moving = bandpass(crop, mm_voxel, shortest=level.shortest)
        # Filtering near a face of HM lacks the data beyond it, which MM does have.
        blur = (level.shortest or 0) / 2
        sides = max(border, blur)
        inner = without_border(weight, hm_voxel, (blur, sides, sides))
        voxel = mm_voxel
        if level.upsample > 1:
            moving, voxel = fourier_resample(
                moving, mm_voxel, mm_voxel.mean() / level.upsample
            )
        optimiser = torch.optim.LBFGS(
            [parameters],
            max_iter=max_iterations,
            tolerance_grad=1e-9,
            tolerance_change=1e-7,
            line_search_fn="strong_wolfe",
        )

        def objective(
            fixed=fixed, moving=moving, voxel=voxel, optimiser=optimiser, inner=inner
        ):
            optimiser.zero_grad()
            with torch.no_grad():
                overlap = inner * (sample(mask_crop, mm_voxel) > 0.99)
            if overlap.sum() < MIN_OVERLAP * inner.sum():
                return (0 * parameters).sum() + 1.0
            moved_mm = sample(moving, voxel)
            correlation = weighted_correlation(fixed, moved_mm, overlap)
            flat = flat_correlation(fixed, moved_mm, overlap)
            volume_part, flat_part = -correlation, -flat
            if expectation is not None:
                # Negative log-likelihood of a scaled copy plus Gaussian noise.
                independent = expectation.independent * float(overlap.sum())
                volume_part, flat_part = (
                    independent * torch.log(1 - c.clamp(min=0) ** 2) / 2
                    for c in (correlation, flat)
                )
            loss = volume_part + projection_weight * flat_part
            if expectation is not None:
                moved = move(parameters, pivot, reach) @ start_matrix
                loss = loss + expectation.penalty(moved)
            loss.backward()
            nonlocal score, evidence
            score = float(correlation.detach())
            evidence = float(volume_part.detach())
            return loss

        optimiser.step(objective)
        loss = float(objective().detach())
    matrix = move(parameters.detach(), pivot, reach).numpy() @ start.matrix
    return RefinementResult(Similarity(matrix), score, loss, evidence)
