"""Place every HM volume in LM through MM, with 90 % error bounds.

Writes placements.csv and placements.json, lm_chained.json for the viewer, and
lm_chained.png with the outlines on LM. The placements are outputs of
register_volumes.py and have to apply to the volumes of the scene.
"""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from measure_link_errors import in_plane_spreads, placements

from magpies.chain import Z_90, Link, bound_90, chain, overlapping, with_in_plane
from magpies.pyramid import open_pyramid
from magpies.resample import volume_centre
from magpies.reslice import outline
from magpies.scene import Result, Scene

LINKS = {"first": "HM in MM", "second": "MM in LM"}
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
SAME_PLACE = 1000.0  # Å in x and y
MARGIN = 4000.0  # Å of LM to show around MM


def as_link(transform, shape, voxel, error) -> Link:
    return Link(
        transform,
        volume_centre(shape, voxel),
        np.array(error["covariance"]),
        error.get("rotation_sd_deg", (0.0, 0.0, 0.0)),
        error.get("scale_sd", 0.0),
    )


def describe(name, placed, lm_voxel, xy_error, direct, direct_variance, note=""):
    """One row of the table. direct: centre of the same HM found in LM itself."""
    bound = bound_90(placed.covariance)
    row = {"volume": name, "note": note, "hm_in_mm_xy_error": xy_error}
    for axis, position, voxel, limit, link in zip(
        "xyz", placed.position, lm_voxel, bound, placed.dominant, strict=True
    ):
        row[f"{axis}_angstrom"] = round(float(position), 1)
        row[f"{axis}_lm_voxel"] = round(float(position / voxel), 2)
        row[f"{axis}_bound90_angstrom"] = round(float(limit), 1)
        row[f"{axis}_dominant_link"] = LINKS[link]
    if direct is not None:
        difference = direct - placed.position
        for axis, d in zip("xyz", difference, strict=True):
            row[f"{axis}_direct_minus_chained_angstrom"] = round(float(d), 1)
        row["found_directly"] = bool(np.abs(difference[:2]).max() < SAME_PLACE)
        together = bound_90(placed.covariance + np.diag(direct_variance))
        for axis, d, limit in zip("xyz", difference, together, strict=True):
            row[f"{axis}_closes"] = row["found_directly"] and bool(abs(d) <= limit)
    return row


def spread(first, second, centre) -> np.ndarray:
    """Mean square difference in x, y and z of the places that two runs agree on."""
    differences = [
        second[n].apply([centre])[0] - t.apply([centre])[0]
        for n, t in first.items()
        if n in second
    ]
    same = [d for d in differences if np.abs(d[:2]).max() < SAME_PLACE]
    variance = np.square(same).mean(0)
    print(f"direct: sd {np.sqrt(variance).round()} Å from {len(same)} volumes")
    return variance


def draw(path, lm, mm_outline, outlines, rows, slices, direct_variance):
    """LM from above and from the side, and the direct placements against the bounds."""
    figure = Figure(figsize=(17, 9.4), layout="constrained")
    grid = figure.add_gridspec(2, 2, width_ratios=(1.25, 1), height_ratios=(1.5, 1))
    above, side, check = (
        figure.add_subplot(g) for g in (grid[:, 0], grid[1, 1], grid[0, 1])
    )
    voxel = lm.voxel_size
    low, high = mm_outline.min(0) - MARGIN, mm_outline.max(0) + MARGIN
    x, y = (
        slice(max(int(a / v), 0), int(b / v))
        for a, b, v in zip(low[:2], high[:2], voxel[:2], strict=True)
    )
    block = np.asarray(lm.levels[0][slice(*slices), y, x], dtype=np.float32)

    def show(axes, image, horizontal, vertical, sizes):
        (h, v), (dh, dv) = (horizontal, vertical), sizes
        extent = [(h.start - 0.5) * dh, (h.stop - 0.5) * dh]
        extent += [(v.start - 0.5) * dv, (v.stop - 0.5) * dv]
        axes.imshow(
            image,
            cmap="gray",
            origin="lower",
            extent=np.array(extent) / 1e4,
            vmin=np.percentile(image, 1),
            vmax=np.percentile(image, 99),
            aspect="equal",
        )

    centres = {r["volume"]: r for r in rows if not r["note"]}
    values = np.array([[r[f"{a}_lm_voxel"] for a in "xyz"] for r in centres.values()])
    first, last = (int(f(values[:, 2])) for f in (np.min, np.max))
    sample = block[first - slices[0] : last - slices[0] + 1].mean(0)
    show(above, sample, x, y, voxel[:2])
    closed = np.vstack([mm_outline, mm_outline[:1]]) / 1e4
    above.plot(closed[:, 0], closed[:, 1], color=ORANGE, linewidth=2)
    above.annotate(
        "MM",
        closed[3, :2],
        color="white",
        xytext=(4, -14),
        textcoords="offset points",
        fontsize=12,
        weight="bold",
    )
    for name, corners in outlines.items():
        closed, row = np.vstack([corners, corners[:1]]) / 1e4, centres[name]
        above.plot(closed[:, 0], closed[:, 1], color=BLUE, linewidth=2)
        position = [row[f"{a}_angstrom"] / 1e4 for a in "xyz"]
        bound = [row[f"{a}_bound90_angstrom"] / 1e4 for a in "xyz"]
        above.add_patch(
            Rectangle(
                np.subtract(position[:2], bound[:2]),
                2 * bound[0],
                2 * bound[1],
                color=BLUE,
                linewidth=0,
            )
        )
        above.annotate(
            name[3:],
            position[:2],
            color="white",
            fontsize=11,
            ha="center",
            va="bottom",
            xytext=(0, 6),
            textcoords="offset points",
            weight="bold",
        )
    above.set_title(
        f"Seen from above (LM slices {first} to {last}). "
        "Small blue boxes: 90 % bounds of the centres",
        loc="left",
        fontsize=12,
    )
    above.set(xlabel="x (µm)", ylabel="y (µm)")

    names = list(centres)
    for row in rows:
        second = bool(row["note"])
        side.errorbar(
            names.index(row["volume"]) + 0.25 * second,
            row["z_lm_voxel"],
            yerr=row["z_bound90_angstrom"] / voxel[2],
            color=ORANGE if second else BLUE,
            marker="o",
            markersize=8,
            linewidth=2,
        )
    side.set_xticks(range(len(names)), [n[3:] for n in names])
    side.set_title(
        "Depth of the centres with 90 % bounds"
        + (" (orange: second possible depth)" if any(r["note"] for r in rows) else ""),
        loc="left",
        fontsize=12,
    )
    side.set(xlabel="HM volume", ylabel="LM slice")
    side.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    side.set_axisbelow(True)
    side.spines[["top", "right"]].set_visible(False)

    key = "{}_direct_minus_chained_angstrom"
    near = [
        r
        for r in centres.values()
        if key.format("x") in r and abs(r[key.format("x")]) < SAME_PLACE
    ]
    chained = np.median(
        [[r[f"{a}_bound90_angstrom"] for a in "xy"] for r in near], axis=0
    )
    together = np.hypot(chained, Z_90 * np.sqrt(direct_variance[:2]))
    for (dx, dy), shade in ((together / 10, "#e4effc"), (chained / 10, "#b6d5f8")):
        check.add_patch(
            Rectangle((-dx, -dy), 2 * dx, 2 * dy, facecolor=shade, edgecolor="none")
        )
    for row in near:
        dx, dy = (row[key.format(a)] / 10 for a in "xy")
        check.plot(dx, dy, "o", color=BLUE, markersize=8)
        check.annotate(
            row["volume"][3:],
            (dx, dy),
            xytext=(6, 4),
            color=INK,
            textcoords="offset points",
            fontsize=10,
        )
    lost = [r["volume"][3:] for r in centres.values() if r not in near]
    check.set_title(
        "Centre found in LM directly minus chained centre. 90 % bounds shaded:\n"
        "dark for the chain, light with the error of the direct match"
        + (f". Not found directly: {', '.join(lost)}" if lost else ""),
        loc="left",
        fontsize=12,
    )
    check.axhline(0, color=MUTED, linewidth=0.6)
    check.axvline(0, color=MUTED, linewidth=0.6)
    check.set(xlabel="x (nm)", ylabel="y (nm)", aspect="equal", adjustable="datalim")
    check.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="scene_lm.json")
    parser.add_argument("--hm-in-mm", type=Path, required=True)
    parser.add_argument("--mm-in-lm", type=Path, required=True)
    parser.add_argument(
        "--errors", type=Path, required=True, help="from measure_link_errors.py"
    )
    parser.add_argument(
        "--second-depth", type=Path, help="other placements some HM volumes fit in MM"
    )
    parser.add_argument("--direct", type=Path, help="HM registered in LM itself")
    parser.add_argument(
        "--direct-repeat", type=Path, help="the same with other HM reconstructions"
    )
    parser.add_argument(
        "--slices", type=int, nargs=2, default=(430, 550), help="LM slices to draw"
    )
    parser.add_argument("--out", type=Path, required=True, help="folder")
    args = parser.parse_args()

    scene = Scene.load(args.scene)
    errors = json.loads(args.errors.read_text())
    pyramids = {
        name: open_pyramid(volume.images["before IsoNet"])
        for name, volume in scene.volumes.items()
    }
    sizes = {n: (p.levels[0].shape, p.voxel_size) for n, p in pyramids.items()}
    lm_voxel = np.asarray(sizes["LM"][1])
    ((_, to_lm),) = placements(args.mm_in_lm).items()
    second = as_link(to_lm, *sizes["MM"], errors["MM in LM"])

    stored = placements(args.hm_in_mm)
    spreads = in_plane_spreads(args.hm_in_mm)
    other = placements(args.second_depth) if args.second_depth else {}
    direct = placements(args.direct) if args.direct else {}
    direct_variance = np.zeros(3)
    if args.direct_repeat:
        centre = volume_centre(*next(v for n, v in sizes.items() if n[:2] == "HM"))
        direct_variance = spread(direct, placements(args.direct_repeat), centre)
    rows, outlines = [], {}
    for number in sorted(stored):
        name = "HM_" + number
        for transform, in_plane, note in (
            (stored[number], spreads[number], ""),
            (other.get(number), None, "second possible depth"),
        ):
            if transform is None:
                continue
            error = np.array(errors["HM in MM"]["covariance"])
            replaced = with_in_plane(error, in_plane)
            source = "image shift" if replaced is error else "spread"
            first = as_link(transform, *sizes[name], {"covariance": replaced})
            placed = chain(first, second)
            found = (
                direct[number].apply([first.centre])[0] if number in direct else None
            )
            rows.append(
                describe(name, placed, lm_voxel, source, found, direct_variance, note)
            )
            if not note:
                outlines[name] = outline(*sizes[name], placed.transform)

    args.out.mkdir(parents=True, exist_ok=True)
    pairs = [
        pair for pair in combinations(outlines, 2)
        if overlapping(*(outlines[n] for n in pair))
    ]  # fmt: skip
    print("overlapping HM volumes:", pairs or "none")
    (args.out / "placements.json").write_text(
        json.dumps({"placements": rows, "overlapping": pairs}, indent=1) + "\n"
    )
    with open(args.out / "placements.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    transforms = {("HM_" + n, "MM"): t for n, t in stored.items()}
    label = "chained to LM"
    if other:
        label += f" (depth uncertain: {', '.join(sorted(other))})"
    Result(label, transforms | {("MM", "LM"): to_lm}).save(args.out / "lm_chained.json")
    mm_outline = outline(*sizes["MM"], to_lm)
    draw(
        args.out / "lm_chained.png",
        pyramids["LM"], mm_outline, outlines, rows, args.slices, direct_variance,
    )  # fmt: skip
    for row in rows:
        print(*(f"{v}" for v in row.values()), sep="  ")


if __name__ == "__main__":
    main()
