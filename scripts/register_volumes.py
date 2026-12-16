"""Register tomograms and store every placement, with control experiments.

For normal use there are `magpies register-hm-mm` and `magpies register-mm-lm`, which do
the same. Only this script can mirror or turn the volumes first.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from magpies.pipeline import Settings
from magpies.registration import register_files


def describe(r):
    depth = r["depth_uncertainty"]
    print(
        f"{Path(r['hm']).name[:14]} centre {np.round(r['centre_mm_voxels'], 1)} "
        f"angle {r['angle']:.0f} "
        f"scale {r['scale']:.4f} 2D {r['score_2d']:.3f} z {r['z_score']:.1f} "
        f"runner-up {r['runner_up']:.2f} 3D {r['score']:.3f} "
        f"depth rival {r['depth_rival']:.2f} "
        f"projection {r['projection_score']:.2f} "
        f"depth ±{np.inf if depth is None else depth:.0f} Å "
        f"halves {r['halves_agreement']:.2f} "
        f"{'reliable' if r['reliable'] else 'UNRELIABLE'}"
        f"{' (all rotations searched)' if r['widened'] else ''}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mm", type=Path)
    parser.add_argument("hm", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--slices",
        type=int,
        nargs=2,
        metavar=("FIRST", "END"),
        help="use only these slices of mm; the LM volume is mostly empty",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="mirror every HM volume along x: real data without a true match",
    )
    parser.add_argument(
        "--turn",
        action="store_true",
        help="turn every HM volume by 90 degrees, to test an unexpected rotation",
    )
    parser.add_argument(
        "--angle-range",
        type=float,
        default=Settings.angle_range,
        help="largest rotation to try first in degrees; 180 always tries all of them",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    def change(hm):
        if args.mirror:
            hm = hm.flip(-1)
        return torch.rot90(hm, 1, (1, 2)) if args.turn else hm

    found = register_files(
        args.mm,
        sorted(args.hm),
        args.device,
        slices=args.slices,
        settings=Settings(angle_range=args.angle_range),
        change=change,
        report=describe,
    )
    summary = {"mirror": args.mirror, "turn": args.turn} | found
    args.out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
