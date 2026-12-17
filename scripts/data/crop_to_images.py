"""Cut a volume that was rebuilt too wide in x to a square around its images.

Usage: crop_to_images.py VOLUME.mrc SUPPLIED.xml CORRECTED.xml

Moving the tilt axis by an offset moves the images in the volume by the opposite
distance in x. The volume is replaced.
"""

import re
import sys
from pathlib import Path

import mrcfile
import numpy as np


def values(xml, tag):
    text = Path(xml).read_text(encoding="utf-8-sig")
    return np.array(re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)[1].split(), float)


path, supplied, corrected = sys.argv[1:]
axis = np.radians(values(supplied, "AxisAngle")[0])
x, y = (
    (values(corrected, tag) - values(supplied, tag)).mean()
    for tag in ("AxisOffsetX", "AxisOffsetY")
)
offset = x * np.cos(axis) + y * np.sin(axis)
with mrcfile.open(path, permissive=True) as volume:
    data, voxel_size = np.array(volume.data), volume.voxel_size.copy()
width = data.shape[1]
moved = round(-offset / float(voxel_size.x))
start = data.shape[2] // 2 - width // 2 + moved
if not 0 <= start <= data.shape[2] - width:
    raise ValueError(f"{path} is too narrow to cut it {moved} voxels from the middle")
with mrcfile.new(path, overwrite=True) as cut:
    cut.set_data(data[:, :, start : start + width])
    cut.voxel_size = voxel_size
print(f"{path} cut {moved} voxels in x from the middle")
