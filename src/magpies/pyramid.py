"""Multi-resolution copies of tomograms in OME-Zarr 0.5, for smooth zooming.

Only x and y are halved from level to level. z stays at full resolution, so a
slice at a given depth shows the same plane at every zoom level.
"""

import argparse
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np
import zarr
from numpy.typing import ArrayLike

CHUNK = (32, 128, 128)
SHARD = (128, 1024, 1024)


@dataclass(frozen=True)
class Pyramid:
    """levels[k] is indexed [z, y, x], with x and y reduced 2**k times.

    voxel_size is that of levels[0], as (x, y, z) in Å.
    """

    levels: list[zarr.Array]
    voxel_size: np.ndarray


def write_pyramid(
    data: np.ndarray,
    voxel_size: ArrayLike,
    path: str | PathLike[str],
    coarsest: int = 512,
) -> None:
    """Halve x and y until both are at most `coarsest` voxels.

    data may be a memory map; it is read in slabs of SHARD[0] slices.
    """
    if Path(path).exists():
        raise FileExistsError(path)
    shapes = [data.shape]
    while max(shapes[-1][1:]) > coarsest:
        z, y, x = shapes[-1]
        shapes.append((z, (y + 1) // 2, (x + 1) // 2))
    group = zarr.create_group(path, zarr_format=3)
    levels = [
        group.create_array(
            str(k),
            shape=shape,
            dtype=np.float32,
            chunks=CHUNK,
            shards=SHARD,
            dimension_names=("z", "y", "x"),
        )
        for k, shape in enumerate(shapes)
    ]
    for start in range(0, data.shape[0], SHARD[0]):
        slab = np.asarray(data[start : start + SHARD[0]], dtype=np.float32)
        for k, level in enumerate(levels):
            if k > 0:
                slab = _halve_xy(slab)
            level[start : start + SHARD[0]] = slab
    # Written last, so an interrupted conversion is not mistaken for a complete one.
    group.attrs["ome"] = _ome_metadata(np.asarray(voxel_size, float), len(levels))


def open_pyramid(path: str | PathLike[str]) -> Pyramid:
    group = zarr.open_group(path, mode="r")
    datasets = group.attrs["ome"]["multiscales"][0]["datasets"]
    scale = datasets[0]["coordinateTransformations"][0]["scale"]
    return Pyramid([group[d["path"]] for d in datasets], np.array(scale[::-1]))


def _halve_xy(slab: np.ndarray) -> np.ndarray:
    """Average 2x2 blocks, repeating the last row or column of odd sizes."""
    _, y, x = slab.shape
    slab = np.pad(slab, ((0, 0), (0, y % 2), (0, x % 2)), mode="edge")
    z, y, x = slab.shape
    return slab.reshape(z, y // 2, 2, x // 2, 2).mean(axis=(2, 4))


def _ome_metadata(voxel_size: np.ndarray, n_levels: int) -> dict:
    datasets = []
    for k in range(n_levels):
        factor = np.array([1, 2**k, 2**k])
        size = voxel_size[::-1]
        datasets.append(
            {
                "path": str(k),
                "coordinateTransformations": [
                    {"type": "scale", "scale": (size * factor).tolist()},
                    {
                        "type": "translation",
                        "translation": (size * (factor - 1) / 2).tolist(),
                    },
                ],
            }
        )
    axes = [{"name": n, "type": "space", "unit": "angstrom"} for n in "zyx"]
    return {"version": "0.5", "multiscales": [{"axes": axes, "datasets": datasets}]}


def main() -> None:
    from magpies.io.mrc import read_volume

    parser = argparse.ArgumentParser(description="Convert an MRC volume to OME-Zarr.")
    parser.add_argument("mrc", type=Path)
    parser.add_argument("zarr", type=Path)
    args = parser.parse_args()
    volume = read_volume(args.mrc)
    write_pyramid(volume.data, volume.voxel_size, args.zarr)


if __name__ == "__main__":
    main()
