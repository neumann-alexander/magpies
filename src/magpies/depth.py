"""Check the depth of a placement by matching parts of the HM volume on their own."""

import numpy as np
import torch
from numpy.typing import ArrayLike

from magpies.geometry import Similarity
from magpies.resample import resample

SHIFTS = np.arange(-800.0, 801.0, 40.0)  # Å
REACH = 200.0  # Å; slanted structures make the best xy position change with depth


def depth_profiles(
    hm: torch.Tensor,
    hm_voxel: ArrayLike,
    mm: torch.Tensor,
    mm_voxel: ArrayLike,
    placement: Similarity,
    parts: torch.Tensor,
    shifts: ArrayLike = SHIFTS,
    reach: float = REACH,
) -> np.ndarray:
    """Best correlation of every part with MM at every depth shift, as [part, shift].

    parts: [part, z, y, x] weights of zero or one. At each depth, xy positions up to
    reach away from the placement are tried.
    """
    weight = parts.to(hm.dtype)
    size = weight.sum((1, 2, 3), keepdim=True)
    template = (hm - (hm * weight).sum((1, 2, 3), keepdim=True) / size) * weight
    strength = template.square().sum((1, 2, 3)).sqrt()
    spectrum, area = (torch.fft.rfft2(v).conj() for v in (template, weight))
    steps = int(reach / hm_voxel[0])
    window = torch.arange(-steps, steps + 1, device=hm.device)
    profiles = []
    for shift in np.asarray(shifts):
        moved = Similarity.from_parameters(translation=(0, 0, shift)) @ placement
        there = resample(mm, mm_voxel, hm.shape, hm_voxel, moved)
        match, energy = (
            torch.fft.irfft2((a * torch.fft.rfft2(b)).sum(1), s=hm.shape[1:])
            for a, b in ((spectrum, there), (area, there.square()))
        )
        score = match / (strength[:, None, None] * energy.clamp(min=1e-6).sqrt())
        near = score[:, window[:, None], window[None]]
        profiles.append(near.flatten(1).max(1).values)
    return torch.stack(profiles, 1).cpu().numpy()


def halves_agreement(
    hm: torch.Tensor,
    hm_voxel: ArrayLike,
    mm: torch.Tensor,
    mm_voxel: ArrayLike,
    placement: Similarity,
    usable: torch.Tensor,
) -> float:
    """How well the depth suits both the upper and the lower half of HM, up to 1.

    Each half is matched on its own at all depths. Its match at the depth of the
    placement is taken as a share of its best one, and the lower share counts.
    """
    halves = upper_and_lower(hm.shape, usable)
    profiles = depth_profiles(hm, hm_voxel, mm, mm_voxel, placement, halves)
    here = np.abs(SHIFTS) <= 40
    best = np.maximum(profiles.max(1), 1e-6)
    return float((profiles[:, here].max(1) / best).min())


def upper_and_lower(shape: tuple[int, int, int], usable: torch.Tensor) -> torch.Tensor:
    """Weights of the upper and the lower half of a volume, for depth_profiles."""
    halves = usable.expand(2, *shape).clone()
    middle = shape[0] // 2
    halves[0, :middle] = 0
    halves[1, middle:] = 0
    return halves
