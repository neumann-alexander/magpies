"""Register tomogram files and describe each placement as a record for JSON.

Written for HM in MM, and also used for MM in LM. The settings are lengths for MM with
its 40 Å voxels. For other voxel sizes all lengths are scaled along.
"""

from collections.abc import Callable, Iterable
from dataclasses import asdict
from os import PathLike

import numpy as np
import torch

from magpies.geometry import Similarity
from magpies.io.mrc import read_volume
from magpies.pipeline import Settings, register
from magpies.resample import volume_centre

TUNED_VOXEL = 40.0  # Å
DEFAULT = Settings()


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
        report(record)
        results.append(record)
    return {
        "mm": str(fixed),
        "mm_voxel_size": mm_voxel.tolist(),
        "slices": slices,
        "settings": asdict(settings),
        "results": results,
    }


def _finite(value: float) -> float | None:
    """JSON has no infinity, so an unlimited error becomes null."""
    return float(value) if np.isfinite(value) else None
