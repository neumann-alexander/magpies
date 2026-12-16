"""Find roughly where an HM volume sits in an MM volume, using 2D projections.

Both volumes must already be comparable: similar voxel size, same band of detail.
Masks are [y, x] maps of usable area.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import ArrayLike

from magpies.correlation import MaskedCorrelator
from magpies.geometry import Similarity
from magpies.preprocess import NORMAL_SPREAD, clip_outliers
from magpies.resample import resample, volume_centre

SCALES = tuple(round(0.95 + 0.01 * step, 2) for step in range(11))


@dataclass(frozen=True)
class Prior:
    """Where the microscope metadata says the HM centre should be in MM.

    centre is (x, y) in Å; radius and angle_range are the largest errors allowed.
    """

    centre: tuple[float, float]
    radius: float
    angle_deg: float
    angle_range: float

    def allows_angle(self, angle_deg: float) -> bool:
        return abs((angle_deg - self.angle_deg + 180) % 360 - 180) <= self.angle_range


@dataclass(frozen=True)
class Candidate:
    """One possible placement with its correlation score."""

    transform: Similarity
    score: float
    angle_deg: float


@dataclass(frozen=True)
class SearchResult:
    """Placements found by the 2D search, best first.

    z_score: height of the best peak above all other positions, in robust standard
    deviations of the score map. runner_up: second-best peak relative to the best.
    agrees_with_prior: whether the scan without prior found the same place; None if
    no prior was given.
    """

    candidates: list[Candidate]
    z_score: float
    runner_up: float
    agrees_with_prior: bool | None
    score_map: np.ndarray


def _placement(hm_centre, position, scale, rotation_deg) -> Similarity:
    return Similarity.from_parameters(
        scale=scale,
        rotation_deg=rotation_deg,
        centre=hm_centre,
        translation=np.subtract(position, hm_centre),
    )


def _template(hm, hm_voxel, placement, shape, voxel):
    """HM turned and scaled as in placement, centred in a box of MM voxels."""
    hm_centre = volume_centre(hm.shape[-3:], hm_voxel)
    box_centre = np.array([n // 2 for n in reversed(shape)]) * voxel
    shift = Similarity.from_parameters(
        translation=box_centre - placement.apply([hm_centre])[0]
    )
    return resample(hm, hm_voxel, shape, voxel, (shift @ placement).inverse())


def _with_mask(volume, mask):
    """Stack a volume with its [y, x] mask so that both are resampled together."""
    if mask is None:
        mask = torch.ones_like(volume[0])
    weight = mask.to(volume.dtype).expand(volume.shape)
    return torch.stack([volume * weight, weight])


class _ScoreMap:
    """Best score per position, and which pose produced it."""

    def __init__(self, shape, device):
        self.score = torch.full(shape, -1.0, device=device)
        self.pose = torch.zeros(shape, dtype=torch.long, device=device)

    def update(self, scores, first_pose):
        best, index = scores.max(0)
        better = best > self.score
        self.score = torch.where(better, best, self.score)
        self.pose = torch.where(better, index + first_pose, self.pose)

    def peaks(self, count, distance, allowed=None):
        """The highest (score, pose, y, x), at least distance voxels apart."""
        score = self.score.clone()
        if allowed is not None:
            score[~allowed] = -1
        y, x = (torch.arange(n, device=score.device) for n in score.shape)
        found = []
        for _ in range(count):
            row, column = divmod(int(score.argmax()), score.shape[1])
            if score[row, column] <= -1:
                break
            found.append(
                (
                    float(score[row, column]),
                    int(self.pose[row, column]),
                    row,
                    column,
                )
            )
            near = (y[:, None] - row) ** 2 + (x[None] - column) ** 2 < distance**2
            score[near] = -1
        return found

    def significance(self, peak):
        background = self.score[self.score > -1]
        middle = background.median()
        spread = NORMAL_SPREAD * (background - middle).abs().median()
        return float((peak - middle) / spread)


def search_2d(
    hm: torch.Tensor,
    hm_voxel: ArrayLike,
    mm: torch.Tensor,
    mm_voxel: ArrayLike,
    *,
    hm_mask: torch.Tensor | None = None,
    mm_mask: torch.Tensor | None = None,
    angles: Iterable[float] = range(360),
    scales: Sequence[float] = SCALES,
    prior: Prior | None = None,
    slab: float | None = None,
    clip: float | None = None,
    candidates: int = 5,
    batch: int = 4,
) -> SearchResult:
    """Match depth slabs over position, in-plane angle and scale.

    HM is usually much thinner than the MM volume, so its projection is compared with
    MM slabs of the same thickness at all depths.

    All angles are always scanned over the whole MM image. With a prior, the answer
    is the best match the prior allows, and the free scan serves as a check on it;
    angles outside the prior are then scanned in steps twice as coarse.

    slab: thickness in Å to match instead of the full HM depth.
    clip: limit for the projections in robust standard deviations. Otherwise a single
    crystal edge in HM can match any other strong edge in MM.
    """
    hm_voxel, mm_voxel = np.asarray(hm_voxel), np.asarray(mm_voxel)
    hm_centre = volume_centre(hm.shape, hm_voxel)

    def slices(volume, voxel, centre):
        count = max(1, min(round(thickness / voxel[2]), volume.shape[0]))
        low = round(centre / voxel[2] - (count - 1) / 2)
        low = min(max(low, 0), volume.shape[0] - count)
        return volume[low : low + count]

    thickness = hm.shape[0] * hm_voxel[2] if slab is None else slab
    thickness = min(thickness, mm.shape[0] * mm_voxel[2])
    first, last = np.array([thickness, 2 * mm.shape[0] * mm_voxel[2] - thickness]) / 2
    steps = int(np.ceil((last - first) / (thickness / 2)))
    depths = np.linspace(first, last, steps + 1) - mm_voxel[2] / 2
    mm_images = torch.stack([slices(mm, mm_voxel, depth).mean(0) for depth in depths])
    hm_image = slices(hm, hm_voxel, hm_centre[2]).mean(0)
    if clip is not None:
        mm_images = torch.stack([clip_outliers(image, clip) for image in mm_images])
        hm_image = clip_outliers(hm_image, clip)
    hm_flat = _with_mask(hm_image[None], hm_mask)
    if mm_mask is None:
        mm_mask = torch.ones_like(mm_images[0])

    diagonal = np.hypot(*(np.array(hm.shape[:0:-1]) * hm_voxel[:2])) * max(scales)
    size = 2 * int(np.ceil(diagonal / mm_voxel[:2].min() / 2)) + 1
    correlator = MaskedCorrelator(mm_images, mm_mask, (size, size))
    poses = [
        (angle, scale)
        for i, angle in enumerate(angles)
        for j, scale in enumerate(scales)
        if prior is None or prior.allows_angle(angle) or (i % 2 == 0 and j % 2 == 1)
    ]
    allowed_pose = torch.tensor(
        [prior is None or prior.allows_angle(angle) for angle, _ in poses],
        device=mm.device,
    )
    free = _ScoreMap(mm.shape[1:], mm.device)
    guided = _ScoreMap(mm.shape[1:], mm.device)
    flat_voxel = (*mm_voxel[:2], 1.0)
    for start in range(0, len(poses), batch):
        stack = torch.stack(
            [
                _template(
                    hm_flat,
                    (*hm_voxel[:2], 1.0),
                    _placement((*hm_centre[:2], 0), (0, 0, 0), scale, (0, 0, angle)),
                    (1, size, size),
                    flat_voxel,
                )[:, 0]
                for angle, scale in poses[start : start + batch]
            ]
        )
        weights = (stack[:, 1] > 0.99).to(stack.dtype)
        allowed = allowed_pose[start : start + batch]
        scores = correlator(stack[:, 0], weights)
        for level in range(len(depths)):
            free.update(scores[:, level], level * len(poses) + start)
            if prior is not None and allowed.any():
                guided.update(
                    scores[allowed, level],
                    level * len(poses) + start + int(allowed.nonzero()[0]),
                )

    distance = min(hm.shape[1:]) * hm_voxel[0] / mm_voxel[0] / 4

    def to_candidate(peak):
        score, pose, row, column = peak
        level, pose = divmod(pose, len(poses))
        angle, scale = poses[pose]
        position = (column * mm_voxel[0], row * mm_voxel[1], depths[level])
        placement = _placement(hm_centre, position, scale, (0, 0, angle))
        return Candidate(placement, score, float((angle + 180) % 360 - 180))

    chosen, allowed_area, agrees = free, None, None
    if prior is not None:
        chosen = guided
        y, x = (torch.arange(n, device=mm.device) for n in mm.shape[1:])
        allowed_area = (
            torch.hypot(
                x[None] * mm_voxel[0] - prior.centre[0],
                y[:, None] * mm_voxel[1] - prior.centre[1],
            )
            <= prior.radius
        )
    peaks = chosen.peaks(max(candidates, 2), distance, allowed_area)
    if not peaks:
        raise ValueError("no position has enough overlap with valid MM data")
    if prior is not None:
        free_best = free.peaks(1, distance)[0]
        agrees = bool(
            np.hypot(free_best[2] - peaks[0][2], free_best[3] - peaks[0][3]) < distance
            and prior.allows_angle(poses[free_best[1] % len(poses)][0])
        )
    return SearchResult(
        candidates=[to_candidate(peak) for peak in peaks[:candidates]],
        z_score=chosen.significance(peaks[0][0]),
        runner_up=peaks[1][0] / peaks[0][0] if len(peaks) > 1 else 0.0,
        agrees_with_prior=agrees,
        score_map=chosen.score.cpu().numpy(),
    )
