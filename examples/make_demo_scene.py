"""Build a demo scene from one MM tomogram.

The "HM" volumes are cut from the MM tomogram itself with known transforms. With the
result "exact" they must blend into their surroundings; "shifted" is wrong on purpose.
They contain no more detail than MM.

Usage: python examples/make_demo_scene.py mm.mrc output_folder
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import affine_transform

from magpies.geometry import Similarity
from magpies.io.mrc import read_volume
from magpies.overview import draw_overview
from magpies.pyramid import write_pyramid
from magpies.scene import Result, Scene

HM_SHAPE = (400, 750, 750)
HM_VOXEL = 8.0

mm_file, folder = Path(sys.argv[1]), Path(sys.argv[2])
folder.mkdir(parents=True)
mm = read_volume(mm_file)
write_pyramid(mm.data, mm.voxel_size, folder / "MM.zarr")

hm_centre = (np.array(HM_SHAPE[::-1]) - 1) * HM_VOXEL / 2
mm_size = mm.extent
placements = {
    "HM_demo_1": ((0.40, 0.45, 0.5), (4.0, -3.0, 12.0), 1.01),
    "HM_demo_2": ((0.60, 0.55, 0.5), (-2.0, 5.0, 85.0), 0.99),
    "HM_demo_3": ((0.45, 0.70, 0.5), (0.0, 0.0, -30.0), 1.00),
}
exact, shifted = {}, {}
volumes = {"MM": {"level": "MM", "images": {"IsoNet": "MM.zarr"}}}
for name, (where, angles, scale) in placements.items():
    to_mm = Similarity.from_parameters(
        scale, angles, np.array(where) * mm_size - hm_centre, hm_centre
    )
    # Fractional MM index of every HM voxel, both as [z, y, x].
    linear = to_mm.matrix[:3, :3] * HM_VOXEL / mm.voxel_size[:, None]
    start = to_mm.matrix[:3, 3] / mm.voxel_size
    hm = affine_transform(
        mm.data, linear[::-1, ::-1], start[::-1], HM_SHAPE, np.float32, order=1
    )
    write_pyramid(hm, (HM_VOXEL,) * 3, folder / f"{name}.zarr")
    exact[name, "MM"] = to_mm
    error = Similarity.from_parameters(translation=(600.0, -400.0, 0.0))
    shifted[name, "MM"] = error @ to_mm
    volumes[name] = {"level": "HM", "images": {"IsoNet": f"{name}.zarr"}}

scene = {"reference": "MM", "volumes": volumes}
(folder / "scene.json").write_text(json.dumps(scene, indent=2) + "\n")
for result in (Result("exact", exact), Result("shifted", shifted)):
    result.save(folder / f"{result.name}.json")
    image = folder / f"overview_{result.name}.png"
    draw_overview(Scene.load(folder / "scene.json"), result, image)
