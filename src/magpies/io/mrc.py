"""Read tomograms from MRC files."""

from dataclasses import dataclass
from os import PathLike

import mrcfile
import numpy as np


@dataclass(frozen=True)
class Volume:
    """A tomogram with its physical geometry.

    data is indexed [z, y, x]; voxel_size and origin are (x, y, z) in Å.
    origin is the value stored in the file header.
    """

    data: np.ndarray
    voxel_size: np.ndarray
    origin: np.ndarray

    @property
    def extent(self) -> np.ndarray:
        """Physical size (x, y, z) in Å."""
        return np.array(self.data.shape[::-1]) * self.voxel_size


def read_volume(path: str | PathLike[str], voxel_size: float | None = None) -> Volume:
    """Open an MRC volume as a read-only memory map, so large files load lazily.

    voxel_size: in Å, replaces the one in the header.
    """
    with mrcfile.mmap(path, mode="r") as mrc:
        header = mrc.header
        axes = (int(header.mapc), int(header.mapr), int(header.maps))
        if axes != (1, 2, 3):
            raise ValueError(
                f"{path}: unsupported axis order {axes}, expected (1, 2, 3)"
            )
        voxel_size = np.array(
            [voxel_size or mrc.voxel_size[k] for k in "xyz"], dtype=float
        )
        if not np.all(voxel_size > 0):
            raise ValueError(f"{path}: voxel size missing from header ({voxel_size})")
        origin = np.array([header.origin[k] for k in "xyz"], dtype=float)
        return Volume(mrc.data, voxel_size, origin)
