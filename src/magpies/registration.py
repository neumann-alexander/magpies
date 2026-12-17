"""Register tomogram files and describe each placement as a record for JSON.

Written for HM in MM, and also used for MM in LM. The settings are lengths for MM with
its 40 Å voxels. For other voxel sizes all lengths are scaled along.
"""

from collections.abc import Callable, Iterable
from dataclasses import asdict
from os import PathLike

import numpy as np
import torch

from magpies.flags import placement_flags
from magpies.geometry import Similarity
from magpies.io.mrc import read_volume
from magpies.pipeline import Settings, register
from magpies.preprocess import bandpass, fourier_resample
from magpies.resample import volume_centre
from magpies.residuals import patch_shifts

TUNED_VOXEL = 40.0  # Å
DEFAULT = Settings()
PART_REACH = 400.0  # Å


def load(
    path: str | PathLike[str],
    device: str,
    slices: tuple[int, int] | None = None,
    voxel_size: float | None = None,
) -> tuple[torch.Tensor, np.ndarray]:
    """Read a volume, or some of its slices, with mean 0 and standard deviation 1."""
    volume = read_volume(path, voxel_size)
    data = volume.data if slices is None else volume.data[slice(*slices)]
    data = torch.as_tensor(np.array(data, dtype=np.float32), device=device)
    return (data - data.mean()) / data.std(), volume.voxel_size


def register_files(
    fixed: str | PathLike[str],
    moving: Iterable[str | PathLike[str]],
    device: str,
    *,
    slices: tuple[int, int] | None = None,
    settings: Settings = DEFAULT,
    fixed_voxel: float | None = None,
    moving_voxel: float | None = None,
    change: Callable[[torch.Tensor], torch.Tensor] = lambda volume: volume,
    report: Callable[[dict], None] = lambda record: None,
) -> dict:
    """Place every moving volume in the fixed one.

    In the records, "mm" stands for the fixed volume and "hm" for a moving one, also
    when MM is placed in LM. Lengths are in Å.

    slices: first and end slice of the fixed volume to use.
    change: applied to every moving volume, for control experiments.
    report: called with every record as soon as it is there.
    """
    mm, mm_voxel = load(fixed, device, slices, fixed_voxel)
    zoom = mm_voxel[0] / TUNED_VOXEL
    to_tuned = Similarity.from_parameters(scale=1 / zoom)
    skipped = slices[0] * mm_voxel[2] if slices else 0.0
    restore = Similarity.from_parameters(translation=(0, 0, skipped))
    results = []
    run = {
        "mm": str(fixed),
        "mm_voxel_size": mm_voxel.tolist(),
        "mm_shape": list(read_volume(fixed, fixed_voxel).data.shape),
        "slices": slices,
        "settings": asdict(settings),
        "results": results,
    }
    detail = (settings.longest, settings.shortest)
    filtered = bandpass(mm, mm_voxel / zoom, *detail, pad_depth=True)
    for path in moving:
        hm, hm_voxel = load(path, device, voxel_size=moving_voxel)
        hm = change(hm)
        found = register(hm, hm_voxel / zoom, mm, mm_voxel / zoom, settings=settings)
        transform = restore @ to_tuned.inverse() @ found.transform @ to_tuned
        centre = transform.apply([volume_centre(hm.shape, hm_voxel)])[0]
        record = {
            "hm": str(path),
            "shape": list(hm.shape),
            "voxel_size": hm_voxel.tolist(),
            "transform": transform.matrix.tolist(),
            "centre_mm_voxels": (centre / mm_voxel).tolist(),
            "scale": transform.scale,
            "angle": found.search.candidates[0].angle_deg,
            "score": found.score,
            "score_2d": found.search.candidates[0].score,
            "z_score": found.search.z_score,
            "runner_up": found.search.runner_up,
            "depth_rival": found.depth_rival,
            "projection_score": found.projection_score,
            "depth_uncertainty": _finite(found.depth_uncertainty * zoom),
            "spread": {k: _finite(v * zoom) for k, v in asdict(found.spread).items()},
            "halves_agreement": found.halves_agreement,
            "reliable": found.reliable,
            "failed_checks": found.failed_checks,
            "widened": found.widened,
        }
        shifts = part_shifts(
            hm, hm_voxel / zoom, filtered, mm_voxel / zoom, found.transform, detail
        )
        record["part_shifts"] = (shifts * zoom).tolist()
        record["flags"] = placement_flags(run, record)
        report(record)
        results.append(record)
    return run


def part_shifts(
    moving: torch.Tensor,
    moving_voxel: np.ndarray,
    fixed: torch.Tensor,
    fixed_voxel: np.ndarray,
    placement: Similarity,
    detail: tuple[float | None, float | None],
) -> np.ndarray:
    """Shifts (n, 3) in Å by which the quarters of a volume would fit better.

    Quarters without a clear match are left out. fixed: already filtered to detail.
    """
    moving, moving_voxel = fourier_resample(moving, moving_voxel, float(fixed_voxel[0]))
    moving = bandpass(moving, moving_voxel, *detail, pad_depth=True)
    if min(moving.shape[1:]) < 4 * PART_REACH / moving_voxel[0] + 2:
        return np.empty((0, 3))
    _, shifts, clear = patch_shifts(
        moving,
        moving_voxel,
        fixed,
        fixed_voxel,
        placement,
        patches=2,
        depths=np.arange(-PART_REACH, PART_REACH + 1, TUNED_VOXEL),
        reach=PART_REACH,
    )
    return shifts[clear]


def _finite(value: float) -> float | None:
    """JSON has no infinity, so an unlimited error becomes null."""
    return float(value) if np.isfinite(value) else None
