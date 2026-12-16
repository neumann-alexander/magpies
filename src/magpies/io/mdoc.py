"""Read acquisition metadata from SerialEM MDOC files."""

import logging
import re
from dataclasses import dataclass
from os import PathLike

import mdocfile
import numpy as np

# mdocfile warns once per image about fields that newer SerialEM versions write.
logging.getLogger("mdocfile").setLevel(logging.ERROR)


@dataclass(frozen=True)
class TiltSeries:
    """What SerialEM recorded for one tilt series, one row per image as recorded.

    pixel_size is in Å; stage positions and image shifts are in µm.
    """

    pixel_size: float
    image_size: tuple[int, int]
    tilt_axis_deg: float
    tilt_deg: np.ndarray
    stage_um: np.ndarray
    stage_z_um: np.ndarray
    image_shift_um: np.ndarray

    @property
    def untilted(self) -> int:
        """Index of the image recorded closest to zero tilt."""
        return int(np.abs(self.tilt_deg).argmin())


def read_tilt_series(path: str | PathLike[str]) -> TiltSeries:
    """Read the MDOC file of one tilt series."""
    table = mdocfile.read(path)
    titles = " ".join(table["titles"].iloc[0])
    axis = re.search(r"Tilt axis angle = (-?[\d.]+)", titles)
    if axis is None:
        raise ValueError(f"{path}: no tilt axis angle in the title lines")
    return TiltSeries(
        pixel_size=float(table["PixelSpacing"].iloc[0]),
        image_size=tuple(int(n) for n in table["ImageSize"].iloc[0]),
        tilt_axis_deg=float(axis[1]),
        tilt_deg=table["TiltAngle"].to_numpy(dtype=float),
        stage_um=np.array(table["StagePosition"].tolist(), dtype=float),
        stage_z_um=table["StageZ"].to_numpy(dtype=float),
        image_shift_um=np.array(table["ImageShift"].tolist(), dtype=float),
    )
