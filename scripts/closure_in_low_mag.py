"""Compare HM directly with LM at its chained place, without using the MM image.

Reports the shift that would fit LM better, within 60 nm in depth and 70 nm sideways.
The rebuilt HM volumes are used, because they are deeper and as coarse as MM.

With --control, the same boxes cut from MM are compared as well. They show what a box
of this size can tell, whatever the error of HM in MM.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from measure_link_errors import DETAIL, PATCH_VOXEL, load, placements

from magpies.geometry import Similarity
from magpies.preprocess import bandpass, fourier_resample
from magpies.resample import resample
from magpies.residuals import patch_shifts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lm", type=Path, required=True)
    parser.add_argument("--slices", type=int, nargs=2, default=(390, 590))
    parser.add_argument("--hm", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--hm-in-mm", type=Path, required=True, help="for the frame of these volumes"
    )
    parser.add_argument("--mm-in-lm", type=Path, required=True)
    parser.add_argument("--control", type=Path, help="the MM volume")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lm, lm_voxel = load(args.lm, args.slices)
    lm = bandpass(lm, lm_voxel, *DETAIL, pad_depth=True)
    cut = Similarity.from_parameters(translation=(0, 0, -args.slices[0] * lm_voxel[2]))
    to_lm = cut @ next(iter(placements(args.mm_in_lm).values()))
    to_mm = placements(args.hm_in_mm)
    mm = load(args.control) if args.control else None

    def compare(volume, voxel, placement):
        volume, voxel = fourier_resample(volume, voxel, PATCH_VOXEL)
        volume = bandpass(volume, voxel, *DETAIL, pad_depth=True)
        _, shifts, clear = patch_shifts(
            volume, voxel, lm, lm_voxel, placement, patches=1
        )
        return {"shift": shifts[0].tolist(), "clear": bool(clear[0])}

    found = {}
    for path in sorted(args.hm):
        name = path.name[11:14]
        hm, voxel = load(path)
        placement = to_lm @ to_mm[name]
        found[name] = {"HM": compare(hm, voxel, placement)}
        if mm:
            same_box = resample(*mm, hm.shape, voxel, to_mm[name])
            found[name]["MM"] = compare(same_box, voxel, placement)
        line = [
            f"{level} {np.round(f['shift'])}{'' if f['clear'] else ' unclear'}"
            for level, f in found[name].items()
        ]
        print(name, *line, flush=True)
    args.out.write_text(json.dumps(found, indent=1) + "\n")


if __name__ == "__main__":
    main()
