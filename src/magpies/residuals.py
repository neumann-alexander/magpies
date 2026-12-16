"""Measure what a placement leaves over: local shifts, and their common part."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import ArrayLike

from magpies.geometry import Similarity
from magpies.resample import resample

MIN_CONTRAST = 5.0  # height of a clear peak in standard deviations of its surroundings


@dataclass(frozen=True)
class SmallSimilarity:
    """Shift (Å), rotation about x, y, z and relative scale that fit local shifts best.

    They act about the mean of the points. residuals are the shifts that remain.
    """

    shift: np.ndarray
    rotation_deg: np.ndarray
    scale: float
    residuals: np.ndarray


def fit_small_similarity(points: np.ndarray, shifts: np.ndarray) -> SmallSimilarity:
    """Least-squares fit to (n, 3) positions and their (n, 3) shifts, both in Å."""
    arms = points - points.mean(0)
    columns = [np.broadcast_to(axis, arms.shape) for axis in np.eye(3)]
    columns += [np.cross(axis, arms) for axis in np.eye(3)]
    design = np.stack([*columns, arms], axis=-1).reshape(-1, 7)
    solution = np.linalg.lstsq(design, shifts.ravel(), rcond=None)[0]
    residuals = shifts - (design @ solution).reshape(shifts.shape)
    return SmallSimilarity(
        solution[:3], np.rad2deg(solution[3:6]), float(solution[6]), residuals
    )


def _peak(scores: torch.Tensor) -> tuple[float, float, float]:
    """Height and position (y, x) of the maximum, refined with a parabola."""
    y, x = divmod(int(scores.argmax()), scores.shape[1])
    position = []
    for line, at in ((scores[:, x], y), (scores[y], x)):
        offset = 0.0
        if 0 < at < len(line) - 1:
            before, top, after = (float(v) for v in line[at - 1 : at + 2])
            offset = (before - after) / 2 / (before - 2 * top + after)
        position.append(at + offset)
    return float(scores[y, x]), *position


def patch_shifts(
    moving: torch.Tensor,
    moving_voxel: ArrayLike,
    fixed: torch.Tensor,
    fixed_voxel: ArrayLike,
    placement: Similarity,
    patches: int = 7,
    depths: Iterable[float] = range(-600, 601, 100),
    reach: float = 700.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shift that would improve the placement, on a grid of patches over the full depth.

    Both volumes should be filtered to the same detail. depths and reach are the
    offsets to try along z and along x and y, in Å of the moving volume. Returns the
    patch middles and the shifts in the fixed volume, and which shifts are clear.
    """
    size = moving.shape[1] // patches
    margin = int(reach / moving_voxel[0])
    window = torch.hann_window(size, periodic=False, device=moving.device)
    window = window[:, None] * window

    def cut(volume, row, column):
        part = volume[
            :, row * size : (row + 1) * size, column * size : (column + 1) * size
        ]
        part = (part - part.mean()) * window
        return torch.fft.rfft2(part), part.norm()

    best = {}
    for depth in depths:
        offset = Similarity.from_parameters(translation=(0, 0, depth))
        around = resample(
            fixed, fixed_voxel, moving.shape, moving_voxel, placement @ offset
        )
        for place in np.ndindex(patches, patches):
            (a, a_norm), (b, b_norm) = cut(moving, *place), cut(around, *place)
            scores = torch.fft.irfft2((b * a.conj()).sum(0), s=(size, size))
            scores = torch.fft.fftshift(scores) / (a_norm * b_norm)
            middle = slice(size // 2 - margin, size // 2 + margin + 1)
            scores = scores[middle, middle]
            height, y, x = _peak(scores)
            if place not in best or height > best[place][0]:
                shift = ((x - margin) * moving_voxel[0], (y - margin) * moving_voxel[1])
                best[place] = (height, height / float(scores.std()), (*shift, depth))
    points = [
        ((c + 0.5) * size - 0.5, (r + 0.5) * size - 0.5, (len(moving) - 1) / 2)
        for r, c in best
    ]
    _, contrast, shifts = zip(*best.values(), strict=True)
    linear = placement.matrix[:3, :3]
    return (
        placement.apply(np.array(points) * np.asarray(moving_voxel)),
        np.array(shifts) @ linear.T,
        np.array(contrast) > MIN_CONTRAST,
    )
