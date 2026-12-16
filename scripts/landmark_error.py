"""Compare a placement of HM in MM with features picked by hand in both volumes.

The CSV holds one feature per line, in voxel indices counted from 0, of the supplied
HM volume (11 Å) and the deep MM volume (40 Å):
feature,hm_x,hm_y,hm_z,mm_x,mm_y,mm_z[,note]

"placement" is the distance between the registered HM feature and the one in MM. It
includes the clicking error. "landmarks alone" predicts every feature from a fit to the
others, so it shows the clicking error without using the registration. The placement
is in doubt if its distances are clearly larger than those.
"""

import argparse
import json
from pathlib import Path

from measure_link_errors import placements

from magpies.landmarks import Landmarks, leave_one_out, summary

FEWEST = 4  # leaving one out has to leave three


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("landmarks", type=Path, help="CSV file")
    parser.add_argument("placements", type=Path, help="JSON with HM in deep MM")
    parser.add_argument("--volume", required=True, help="HM volume, such as 003")
    parser.add_argument(
        "--zyx",
        action="store_true",
        help="the coordinates are in the order z, y, x, as napari exports them",
    )
    parser.add_argument("--hm-voxel", type=float, default=11.0)
    parser.add_argument("--mm-voxel", type=float, default=40.0)
    parser.add_argument("--out", type=Path, help="write the numbers as JSON")
    args = parser.parse_args()

    points = Landmarks.read(args.landmarks, args.hm_voxel, args.mm_voxel, args.zyx)
    stored = placements(args.placements)
    if args.volume not in stored:
        parser.error(f"no placement of {args.volume}; there are {', '.join(stored)}")
    results = {"placement": summary(stored[args.volume].apply(points.hm) - points.mm)}
    if len(points.names) >= FEWEST:
        results["landmarks alone"] = summary(leave_one_out(points.hm, points.mm))
    else:
        print(f"landmarks alone: needs at least {FEWEST} features")

    width = max(len(n) for n in (*points.names, "RMS"))
    print(" " * width, *(f"{name + ' xy / z (Å)':>28}" for name in results))
    for i, name in enumerate(points.names):
        cells = (f"{d.xy[i]:.0f} / {d.z[i]:.0f}" for d in results.values())
        print(f"{name:{width}}", *(f"{c:>28}" for c in cells))
    cells = (f"{d.rms_xy:.0f} / {d.rms_z:.0f}" for d in results.values())
    print(f"{'RMS':{width}}", *(f"{c:>28}" for c in cells))
    if args.out:
        report = {
            name: {
                "rms_xy": d.rms_xy,
                "rms_z": d.rms_z,
                "features": {
                    n: {"xy": float(xy), "z": float(z)}
                    for n, xy, z in zip(points.names, d.xy, d.z, strict=True)
                },
            }
            for name, d in results.items()
        }
        args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
