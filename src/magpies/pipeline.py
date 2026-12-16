"""Place one HM volume in an MM volume, from raw arrays to a refined transform."""

from dataclasses import dataclass, replace
from operator import attrgetter

import numpy as np
import torch
from numpy.typing import ArrayLike

from magpies.depth import halves_agreement
from magpies.geometry import Similarity
from magpies.preprocess import (
    bandpass,
    clip_outliers,
    coverage_mask,
    fourier_resample,
    ice_mask,
    whiten,
)
from magpies.refine import (
    LEVELS,
    Expectation,
    refine,
    weighted_correlation,
    without_border,
)
from magpies.resample import resample, volume_centre
from magpies.search import Prior, SearchResult, search_2d
from magpies.uncertainty import Uncertainty, placement_uncertainty

# Set on the synthetic benchmark and on mirrored real volumes, which have no match.
MAX_RUNNER_UP = 0.75
MIN_SCORE = 0.10
MAX_DEPTH_RIVAL = 0.85
MIN_HALVES_AGREEMENT = 0.95
SAME_DEPTH = 200.0  # Å; matches closer than this in depth count as one
DEPTH_TARGET = 80.0  # Å
DEPTH_SPREAD = 1500.0  # Å; calibrated so that 90 % of the true errors are smaller


def is_distinct(runner_up: float, score: float) -> bool:
    """Whether a match stands out from other places in MM, whatever its depth."""
    return runner_up <= MAX_RUNNER_UP and score >= MIN_SCORE


def failed_checks(
    runner_up: float,
    score: float,
    depth_rival: float,
    projection_score: float,
    uncertainty: float,
    halves: float,
) -> list[str]:
    """What speaks against a match, by the names used in the result files.

    runner_up: score of the best match elsewhere, as a share of the best one.
    depth_rival: the same for the evidence at other depths.
    projection_score: correlation of the depth projections at the final placement.
    Projecting averages noise away, so it should not fall below the 3D score. If it
    does, the refinement has slid along slanted structures to a wrong position.
    uncertainty: of the depth in Å, near the depth that was found.
    halves: how well the depth suits the upper and the lower half on their own.
    """
    passed = {
        "runner_up": runner_up <= MAX_RUNNER_UP,
        "score": score >= MIN_SCORE,
        "depth_rival": depth_rival <= MAX_DEPTH_RIVAL,
        "projection_score": projection_score >= score,
        "depth_uncertainty": uncertainty <= DEPTH_TARGET,
        "halves_agreement": halves >= MIN_HALVES_AGREEMENT,
    }
    return [name for name, ok in passed.items() if not ok]


def is_reliable(*evidence: float) -> bool:
    """Whether a match stands out in 2D and in depth, with enough support in 3D.

    evidence: as for failed_checks.
    """
    return not failed_checks(*evidence)


@dataclass(frozen=True)
class Settings:
    """Lengths in Å. longest and shortest bound the detail used for matching.

    angle_range: largest rotation between HM and MM to search first, in degrees. Tilt
    series from one microscope show the tilt axis at nearly the same angle. If that
    finds no distinct match, all rotations are searched.
    worth_refining: 2D matches scoring below this share of the best are dropped.
    """

    longest: float | None = 800.0
    shortest: float | None = 120.0
    clip: float = 4.0
    clip_projections: float | None = 3.0
    whiten: bool = True  # in the 2D search only
    border: float = 200.0
    mask_ice: bool = False
    slab: float | None = None
    angle_step: int = 1
    angle_range: float = 10.0
    candidates: int = 5
    worth_refining: float = 0.8
    depth_starts: tuple[float, ...] = tuple(range(-1000, 1001, 200))
    expectation: Expectation | None = Expectation()
    projection_weight: float = 1.0  # only for redoing a fit that slid sideways


@dataclass(frozen=True)
class Registration:
    """Result of every stage, so that each can be checked on its own.

    widened: whether all rotations had to be searched.
    spread: how far the placement may be off, given that it is at the right maximum.
    """

    transform: Similarity
    score: float
    search: SearchResult
    starts_tried: int
    depth_rival: float
    projection_score: float
    depth_uncertainty: float
    halves_agreement: float
    spread: Uncertainty
    widened: bool = False

    @property
    def reliable(self) -> bool:
        return not self.failed_checks

    @property
    def failed_checks(self) -> list[str]:
        return failed_checks(
            self.search.runner_up,
            self.score,
            self.depth_rival,
            self.projection_score,
            self.depth_uncertainty,
            self.halves_agreement,
        )


def depth_uncertainty(
    hm: torch.Tensor,
    hm_voxel: ArrayLike,
    mm: torch.Tensor,
    mm_voxel: ArrayLike,
    placement: Similarity,
    usable: torch.Tensor,
    border: float = 0.0,
) -> float:
    """Depth error in Å that about 90 % of such placements stay below.

    The log-likelihood of the match drops when HM is moved up or down. The less it
    drops, the less is known about the depth; the error falls with its square root.
    Infinite if a move improves the match.
    """
    weight = without_border(
        usable.to(hm.dtype).expand(hm.shape), np.asarray(hm_voxel), (0, border, border)
    )
    both = torch.stack([mm, torch.ones_like(mm)])

    def information(shift):
        moved = Similarity.from_parameters(translation=(0, 0, shift)) @ placement
        sampled, inside = resample(both, mm_voxel, hm.shape, hm_voxel, moved)
        overlap = weight * (inside > 0.99)
        if not overlap.any():
            return 0.0
        correlation = float(weighted_correlation(hm, sampled, overlap))
        return -np.log(1 - max(correlation, 0.0) ** 2) / 2

    nearby = max(information(shift) for shift in (-DEPTH_TARGET, DEPTH_TARGET))
    lost = float(weight.sum()) * (information(0.0) - nearby)
    return float(DEPTH_SPREAD / np.sqrt(lost)) if lost > 0 else np.inf


def angles_to_search(step: int, limit: float) -> list[int]:
    """Whole degrees in steps from 0, at most limit away from it on either side."""
    return [a for a in range(0, 360, step) if min(a, 360 - a) <= limit]


def prepare(
    volume: torch.Tensor, voxel_size: ArrayLike, settings: Settings
) -> tuple[torch.Tensor, torch.Tensor]:
    """Filter and clip a volume, and map its usable area as [y, x]."""
    filtered = bandpass(
        volume, voxel_size, settings.longest, settings.shortest, pad_depth=True
    )
    usable = coverage_mask(filtered)
    if settings.mask_ice:
        usable = usable & ~ice_mask(filtered)
    return clip_outliers(filtered, settings.clip), usable


def projection_correlation(
    hm: torch.Tensor,
    hm_voxel: ArrayLike,
    mm: torch.Tensor,
    mm_voxel: ArrayLike,
    placement: Similarity,
    usable: torch.Tensor,
    clip: float | None = None,
) -> float:
    """Correlation of the depth projections of HM and of MM in the same place.

    usable: [y, x] map of the HM area to compare.
    clip: limit in robust standard deviations, so that ice present in only one of the
    volumes does not decide the result.
    """
    both = resample(
        torch.stack([mm, torch.ones_like(mm)]), mm_voxel, hm.shape, hm_voxel, placement
    )
    inside = both[1] > 0.99
    depth = inside.sum(0)
    hm_flat, mm_flat = (
        (volume * inside).sum(0) / depth.clamp(min=1) for volume in (hm, both[0])
    )
    if clip is not None:
        hm_flat, mm_flat = clip_outliers(hm_flat, clip), clip_outliers(mm_flat, clip)
    compared = usable & (depth > depth.max() / 2)
    return float(weighted_correlation(hm_flat, mm_flat, compared))


def register(
    hm: torch.Tensor,
    hm_voxel: ArrayLike,
    mm: torch.Tensor,
    mm_voxel: ArrayLike,
    *,
    prior: Prior | None = None,
    settings: Settings = Settings(),
) -> Registration:
    """Search in 2D, then refine the best few matches in 3D and keep the best.

    An uncertain depth does not widen the search: other rotations cannot settle it.
    """
    volumes = (hm, hm_voxel, mm, mm_voxel)
    found = _register_once(*volumes, prior, settings)
    if settings.angle_range >= 180 or is_distinct(found.search.runner_up, found.score):
        return found
    everywhere = replace(settings, angle_range=180.0)
    return replace(_register_once(*volumes, prior, everywhere), widened=True)


def _register_once(hm, hm_voxel, mm, mm_voxel, prior, settings) -> Registration:
    hm, hm_voxel = fourier_resample(hm, hm_voxel, float(mm_voxel[0]))
    hm, hm_mask = prepare(hm, hm_voxel, settings)
    mm, mm_mask = prepare(mm, mm_voxel, settings)
    volumes = (hm, hm_voxel, mm, mm_voxel)
    flattened = volumes
    if settings.whiten:
        flattened = (whiten(hm), hm_voxel, whiten(mm), mm_voxel)
    masks = {"hm_mask": hm_mask, "mm_mask": mm_mask}
    search = search_2d(
        *flattened,
        **masks,
        angles=angles_to_search(settings.angle_step, settings.angle_range),
        prior=prior,
        slab=settings.slab,
        clip=settings.clip_projections,
        candidates=settings.candidates,
    )

    # The missing wedge blurs depth, so the score has several local maxima there.
    # Tilts start at zero: searching them on a grid mostly picks up noise.
    def depth(transform):
        return transform.apply([volume_centre(hm.shape, hm_voxel)])[0][2]

    worthy = settings.worth_refining * search.candidates[0].score
    starts = [
        Similarity.from_parameters(translation=(0, 0, shift)) @ candidate.transform
        for candidate in search.candidates
        if candidate.score >= worthy
        for shift in settings.depth_starts
    ]
    starts = [s for s in starts if 0 <= depth(s) <= mm.shape[0] * mm_voxel[2]]

    def polish(start, levels, projection_weight):
        return refine(
            *volumes,
            start,
            **masks,
            levels=levels,
            border=settings.border,
            expectation=settings.expectation,
            projection_weight=projection_weight,
        )

    def refine_all(projection_weight):
        rough = [polish(start, LEVELS[1:2], projection_weight) for start in starts]
        rough.sort(key=attrgetter("loss"))
        fine = [polish(r.transform, LEVELS[1:], projection_weight) for r in rough[:3]]
        best = min(fine, key=attrgetter("loss"))
        flat = projection_correlation(
            *volumes, best.transform, hm_mask, settings.clip_projections
        )
        return rough, best, flat

    rough, best, projection_score = refine_all(0.0)
    if projection_score < best.score and settings.projection_weight:
        # The fit slid along a strong slanted membrane. The projections hold it in
        # place, but counting them always would make the depth less accurate.
        rough, best, projection_score = refine_all(settings.projection_weight)

    sides = (0, settings.border, settings.border)
    inner = without_border(hm_mask[None].to(hm.dtype), hm_voxel, sides)[0]

    # Projections look alike at all depths, so only the volumes can tell them apart.
    strongest = min(min(r.evidence for r in rough), -1e-9)
    rivals = [
        r.evidence
        for r in rough
        if abs(depth(r.transform) - depth(best.transform)) > SAME_DEPTH
    ]
    depth_rival = max(min(rivals, default=0.0) / strongest, 0.0)
    return Registration(
        best.transform,
        best.score,
        search,
        len(starts),
        depth_rival,
        projection_score,
        depth_uncertainty(*volumes, best.transform, hm_mask, settings.border),
        halves_agreement(*volumes, best.transform, inner),
        placement_uncertainty(
            *volumes, best.transform, inner.expand(hm.shape), settings.expectation
        ),
    )
