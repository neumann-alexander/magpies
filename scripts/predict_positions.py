"""Predict HM positions in MM from image shift and compare them with the search.

Every HM volume is predicted with a calibration fitted to the other placements.
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from magpies.image_shift import ShiftCalibration
from magpies.io.mdoc import read_tilt_series
from magpies.io.mrc import read_volume

HM_SIZE = 552 * 11.0  # Å


def name(path) -> str:
    return re.search(r"ts_\d+", Path(path).name)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mm", required=True, help="MM volume for the background")
    parser.add_argument("--mdocs", required=True, help="folder with the HM MDOC files")
    parser.add_argument(
        "--placements", required=True, help="JSON written by the HM search"
    )
    parser.add_argument(
        "--exclude", nargs="*", default=[], help="placements not used in fits"
    )
    parser.add_argument("--slices", nargs=2, type=int, default=(55, 105))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    placements = {
        name(r["hm"]): r
        for r in json.loads(Path(args.placements).read_text())["results"]
    }
    files = {name(f): f for f in sorted(Path(args.mdocs).glob("*.mdoc"))}
    names = sorted(set(placements) & set(files))
    series = [read_tilt_series(files[n]) for n in names]
    shift = np.array([s.image_shift_um[s.untilted] for s in series])
    mm = read_volume(args.mm)
    placed = (
        np.array([placements[n]["centre_mm_voxels"][:2] for n in names])
        * mm.voxel_size[0]
    )
    usable = np.array(
        [placements[n]["reliable"] and n not in args.exclude for n in names]
    )

    predicted = np.empty_like(placed)
    for i in range(len(names)):
        others = usable & (np.arange(len(names)) != i)
        predicted[i] = ShiftCalibration.fit(shift[others], placed[others]).predict(
            shift[i : i + 1]
        )
    distance = np.linalg.norm(predicted - placed, axis=1) / 10
    calibration = ShiftCalibration.fit(shift[usable], placed[usable])

    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "matrix_angstrom_per_um": calibration.matrix.tolist(),
        "offset_angstrom": calibration.offset.tolist(),
        "volumes": {
            n: {
                "image_shift_um": shift[i].tolist(),
                "predicted_angstrom": predicted[i].tolist(),
                "placed_angstrom": placed[i].tolist(),
                "distance_nm": distance[i],
                "used_in_fits": bool(usable[i]),
            }
            for i, n in enumerate(names)
        },
    }
    (args.output / "positions.json").write_text(json.dumps(report, indent=2))
    for n, d, u in zip(names, distance, usable, strict=True):
        print(n, f"{d:.1f} nm", "" if u else "(not used in fits)")

    image = np.asarray(mm.data[slice(*args.slices)], dtype=np.float32).mean(0)
    extent = [0, mm.extent[0] / 1e4, 0, mm.extent[1] / 1e4]
    fig, ax = plt.subplots(figsize=(10, 10))
    low, high = np.percentile(image, (1, 99))
    ax.imshow(image, cmap="gray", vmin=low, vmax=high, origin="lower", extent=extent)
    for i, n in enumerate(names):
        for centre, colour, style in (
            (placed[i], "orange", "-"),
            (predicted[i], "cyan", "--"),
        ):
            corner = (centre - HM_SIZE / 2) / 1e4
            side = HM_SIZE / 1e4
            ax.add_patch(
                plt.Rectangle(
                    corner, side, side, fill=False, color=colour, ls=style, lw=1.6
                )
            )
        ax.text(
            *(placed[i] / 1e4),
            f"{n[3:]}\n{distance[i]:.0f} nm",
            color="white",
            ha="center",
        )
    ax.plot([], [], color="orange", label="found in the image")
    ax.plot([], [], color="cyan", ls="--", label="predicted from image shift")
    ax.legend(loc="upper right")
    ax.set(xlabel="x (µm)", ylabel="y (µm)", title="High-mag volumes on medium mag")
    fig.tight_layout()
    fig.savefig(args.output / "positions.png", dpi=110)


if __name__ == "__main__":
    main()
