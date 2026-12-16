"""Estimate how far a refined placement may be from the true one."""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import ArrayLike

from magpies.geometry import Similarity
from magpies.preprocess import fourier_resample
from magpies.refine import Expectation, move, without_border
from magpies.resample import crop_to_footprint, resample, volume_centre

BLOCK = 500.0  # Å; filtering makes voxels closer than this depend on each other
STEP = 10.0  # Å; movement used to measure slopes
DRAWS = 1000
EDGE = 80.0  # Å; filtering distorts MM this close to its faces


@dataclass(frozen=True)
class Uncertainty:
    """Errors in Å that 90 % of such placements should stay below.

    Both are means over the HM volume, like in_plane and depth in evaluation.py.
    """

    in_plane: float
    depth: float


def placement_uncertainty(
    hm: torch.Tensor,
    hm_voxel: ArrayLike,
    mm: torch.Tensor,
    mm_voxel: ArrayLike,
    placement: Similarity,
    weight: torch.Tensor,
    expectation: Expectation | None = None,
    block: float = BLOCK,
) -> Uncertainty:
    """Judge a placement by how much the parts of HM disagree about it.

    At the best placement, the pulls of all blocks of HM on rotation, scale and
    position cancel out. How much they scatter, divided by how sharply the match is
    peaked, is the spread of the placement over repeated measurements (the sandwich
    estimator). It needs no noise model, but knows only this one maximum: a placement
    at a wrong depth can still look precise.

    hm, mm: volumes as they were matched. weight: the part of HM that counts, 0 or 1.
    """
    hm_voxel = np.asarray(hm_voxel, dtype=float)
    centre = volume_centre(hm.shape, hm_voxel)
    reach = float(np.linalg.norm(centre[:2]))
    pivot = torch.as_tensor(placement.apply([centre])[0])
    crop, offset = crop_to_footprint(
        mm, mm_voxel, placement, hm.shape, hm_voxel, margin=400.0
    )
    usable = without_border(torch.ones_like(mm), mm_voxel, (EDGE, EDGE, EDGE))
    inside, _ = crop_to_footprint(
        usable, mm_voxel, placement, hm.shape, hm_voxel, margin=400.0
    )
    to_crop = Similarity.from_parameters(translation=-offset)
    weight = weight * (
        resample(inside, mm_voxel, hm.shape, hm_voxel, to_crop @ placement) > 0.99
    )
    fine, fine_voxel = fourier_resample(crop * inside, mm_voxel, np.mean(mm_voxel) / 2)
    weight = weight.double()
    total = weight.sum()

    def normalised(volume):
        volume = (volume - (volume * weight).sum() / total) * weight
        return volume / volume.norm()

    def moved_mm(parameters):
        matrix = move(torch.as_tensor(parameters), pivot, reach).numpy()
        moved = to_crop @ Similarity(matrix) @ placement
        return normalised(resample(fine, fine_voxel, hm.shape, hm_voxel, moved))

    fixed = normalised(hm)
    steps = STEP * np.eye(7)

    def correlation(parameters):
        return float((fixed * moved_mm(parameters)).sum())

    here = moved_mm(np.zeros(7))
    best = float((fixed * here).sum())
    single = {
        (i, sign): correlation(sign * steps[i]) for i in range(7) for sign in (-1, 1)
    }
    curvature = np.zeros((7, 7))
    for i in range(7):
        curvature[i, i] = single[i, -1] + single[i, 1] - 2 * best
        for j in range(i):
            corners = sum(
                a * b * correlation(a * steps[i] + b * steps[j])
                for a in (-1, 1)
                for b in (-1, 1)
            )
            curvature[i, j] = curvature[j, i] = corners / 4
    curvature = -curvature / STEP**2

    labels, count = _block_labels(hm.shape, hm_voxel, block)
    pulls = np.zeros((7, count))
    remainder = fixed - best * here
    for i in range(7):
        slope = (moved_mm(steps[i]) - moved_mm(-steps[i])) / (2 * STEP)
        per_block = torch.zeros(count, dtype=torch.float64, device=hm.device)
        per_block.index_add_(0, labels.to(hm.device), (remainder * slope).ravel())
        pulls[i] = per_block.cpu().numpy()
    scatter = pulls @ pulls.T

    if expectation is not None:
        # The refinement also pulls tilt and scale towards their expected values.
        information = expectation.independent * float(total) * best / (1 - best**2)
        start = torch.as_tensor(placement.matrix)

        def penalty(parameters):
            matrix = move(torch.as_tensor(parameters), pivot, reach) @ start
            return float(expectation.penalty(matrix))

        prior = np.zeros((7, 7))
        for i in range(7):
            for j in range(7):
                prior[i, j] = sum(
                    a * b * penalty(a * steps[i] + b * steps[j])
                    for a in (-1, 1)
                    for b in (-1, 1)
                ) / (4 * STEP**2)
        curvature = curvature + prior / information
        scatter = scatter + prior / information**2
    if np.linalg.eigvalsh(curvature).min() <= 0:
        return Uncertainty(np.inf, np.inf)
    spread = np.linalg.solve(curvature, np.linalg.solve(curvature, scatter).T)
    return _summary(spread, placement, hm.shape, hm_voxel, reach)


def _block_labels(shape, voxel_size, block):
    """Number the in-plane blocks, each through the full depth."""
    rows, columns = (
        (torch.arange(n) * step / (n * step / max(1, round(n * step / block)))).long()
        for n, step in zip(shape[1:], voxel_size[1::-1], strict=True)
    )
    labels = rows[:, None] * (columns.max() + 1) + columns
    return labels.expand(shape).ravel(), int(labels.max()) + 1


def _summary(spread, placement, shape, voxel_size, reach) -> Uncertainty:
    """Turn the covariance of the seven parameters into errors over the volume."""
    draws = np.random.default_rng(0).multivariate_normal(
        np.zeros(7), (spread + spread.T) / 2, DRAWS, check_valid="ignore"
    )
    far = (np.array(shape[::-1]) - 1) * voxel_size
    grid = np.meshgrid(*[np.linspace(0, f, 5) for f in far], indexing="ij")
    points = placement.apply(np.stack(grid, -1).reshape(-1, 3))
    arms = (points - placement.apply([far / 2])[0]) / reach
    turn, shift, growth = draws[:, None, :3], draws[:, None, 3:6], draws[:, None, 6:]
    offset = np.cross(turn, arms[None]) + shift + growth * arms[None]
    in_plane = np.linalg.norm(offset[..., :2], axis=-1).mean(1)
    depth = np.abs(offset[..., 2]).mean(1)
    return Uncertainty(*(float(np.percentile(e, 90)) for e in (in_plane, depth)))
