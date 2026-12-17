"""Write placements in the conventions of other programs."""

import json
from os import PathLike
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from magpies.geometry import Similarity
from magpies.records import fixed_path, fixed_voxel_size, geometry, pair


def to_organiser_transform(
    placement: Similarity, high_voxel: ArrayLike, low_voxel: ArrayLike
) -> np.ndarray:
    """4 x 4 matrix for check_correlations_3d of ML4MicroscopyHackathon3.

    Ours takes x, y, z in Å from high to low mag. Theirs takes array indices z, y, x
    in the same direction, which scipy's affine_transform(low, matrix) expects. Both
    count from the middle of the first voxel, so the origin does not move. The voxel
    sizes (x, y, z in Å) end up in the scale of the matrix.
    """
    to_angstrom = np.diag([*np.asarray(high_voxel), 1.0])
    to_index = np.diag([*(1 / np.asarray(low_voxel)), 1.0])
    swap = np.eye(4)[[2, 1, 0, 3]]
    return swap @ to_index @ placement.matrix @ to_angstrom @ swap


def export_placements(
    runs: list[dict], folder: str | PathLike[str], organiser: bool
) -> list[Path]:
    """Write one file per placement and return their paths.

    organiser: text for check_correlations_3d, otherwise JSON with our own matrix.
    """
    files = {}
    for run in runs:
        level, fixed = pair(run).split(" in ")[1], fixed_path(run)
        target = Path(fixed).stem if level == "?" else level
        low = fixed_voxel_size(run)
        for record in run["results"]:
            placement = Similarity(np.array(record["transform"]))
            high = [float(v) for v in geometry(record)[1]]
            name = f"{Path(record['hm']).stem}_in_{target}"
            name += ".txt" if organiser else ".json"
            if name in files:
                raise ValueError(f"two placements would both be written to {name}")
            if organiser:
                matrix = to_organiser_transform(placement, high, low)
                rows = "\n".join(" ".join(f"{v:.12g}" for v in row) for row in matrix)
                files[name] = (
                    f"# {Path(record['hm']).name} in {Path(fixed).name}, "
                    f"reliable: {'yes' if record['reliable'] else 'no'}\n"
                    "# [z, y, x, 1] voxel indices, smaller to larger volume\n"
                    f"{rows}\n"
                )
            else:
                content = {
                    "moving": record["hm"],
                    "fixed": fixed,
                    "convention": "column vectors (x, y, z, 1) in Å, moving to fixed; "
                    "0 is the middle of the first voxel",
                    "matrix": placement.matrix.tolist(),
                    "moving_voxel_size": high,
                    "fixed_voxel_size": [float(v) for v in low],
                    "reliable": record["reliable"],
                }
                files[name] = json.dumps(content, indent=1, ensure_ascii=False) + "\n"
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return [folder / name for name in files]
