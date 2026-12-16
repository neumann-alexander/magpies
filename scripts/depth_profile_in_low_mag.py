"""Match MM and HM with LM at every depth around the chained placement.

Uses the filter of the registration in LM. Besides the whole MM and its halves, the
boxes of the HM volumes are compared three ways: HM with LM, the same box of MM with LM,
and HM with MM. Writes profiles.json and a figure.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from measure_link_errors import load, placements
from register_volumes import TUNED_VOXEL

from magpies.depth import depth_profiles, upper_and_lower
from magpies.geometry import Similarity
from magpies.pipeline import Settings, prepare
from magpies.preprocess import fourier_resample
from magpies.resample import resample

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BORDER = 5  # LM voxels left out at the sides, as in the registration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lm", type=Path, required=True)
    parser.add_argument("--slices", type=int, nargs=2, default=(390, 590))
    parser.add_argument("--mm", type=Path, required=True)
    parser.add_argument("--mm-in-lm", type=Path, required=True)
    parser.add_argument("--hm", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--hm-in-mm", type=Path, required=True, help="for the frame of these volumes"
    )
    parser.add_argument("--range", type=float, default=4000.0, help="Å")
    parser.add_argument("--step", type=float, default=100.0, help="Å")
    parser.add_argument("--longest", type=float, default=2800.0, help="Å")
    parser.add_argument("--out", type=Path, required=True, help="folder")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    shifts = np.arange(-args.range, args.range + 1, args.step)

    lm, lm_voxel = load(args.lm, args.slices)
    zoom = lm_voxel[0] / TUNED_VOXEL
    settings = Settings(longest=args.longest / zoom)
    tuned = Similarity.from_parameters(scale=1 / zoom)

    def filtered(volume, voxel):
        volume, voxel = fourier_resample(volume.to(device), voxel / zoom, TUNED_VOXEL)
        return *prepare(volume, voxel, settings), voxel

    def profile(moving, fixed, placement, parts=None):
        volume, usable, voxel = moving
        if parts is None:
            parts = torch.zeros((1, *volume.shape), device=device)
            inner = slice(BORDER, -BORDER)
            parts[..., inner, inner] = usable[inner, inner].to(parts.dtype)
        return depth_profiles(
            volume, voxel, fixed[0], fixed[2],
            tuned @ placement @ tuned.inverse(), parts, shifts / zoom, reach=100.0,
        )  # fmt: skip

    cut = Similarity.from_parameters(translation=(0, 0, -args.slices[0] * lm_voxel[2]))
    to_lm = cut @ next(iter(placements(args.mm_in_lm).values()))
    raw, mm_voxel = load(args.mm)
    low, medium = filtered(lm, lm_voxel), filtered(raw, mm_voxel)
    corners = [(0, 0, 0), (0, 0, (len(raw) - 1) * mm_voxel[2])]
    print("MM covers LM slices", (to_lm.apply(corners)[:, 2] / lm_voxel[2]
          + args.slices[0]).round(1), "of", args.slices)  # fmt: skip

    halves = upper_and_lower(medium[0].shape, medium[1])
    whole = profile(medium, low, to_lm, halves.sum(0, keepdim=True).bool())
    curves = dict(zip(("whole", "upper", "lower"),
                      np.concatenate([whole, profile(medium, low, to_lm, halves)]),
                      strict=True))  # fmt: skip
    boxes = {"HM in LM": [], "MM box in LM": [], "HM in MM": []}
    to_mm = placements(args.hm_in_mm)
    names = [p.name[11:14] for p in sorted(args.hm)]
    for name, path in zip(names, sorted(args.hm), strict=True):
        volume, voxel = load(path)
        hm = filtered(volume, voxel)
        box = filtered(resample(raw, mm_voxel, volume.shape, voxel, to_mm[name]), voxel)
        place = to_lm @ to_mm[name]
        boxes["HM in LM"].append(profile(hm, low, place)[0])
        boxes["MM box in LM"].append(profile(box, low, place)[0])
        boxes["HM in MM"].append(profile(hm, medium, to_mm[name])[0])
    means = {kind: np.mean(values, 0) for kind, values in boxes.items()}

    for kind, curve in {**curves, **means}.items():
        inside = curve[1:-1]
        peak = np.flatnonzero((inside > curve[:-2]) & (inside >= curve[2:])) + 1
        best = sorted(peak, key=lambda i: -curve[i])[:4]
        half = shifts[curve > curve[best[0]] / 2] / 10
        print(f"{kind:13s} at 0: {curve[len(curve) // 2]:.3f}  peaks (nm: score)",
              {int(shifts[i] / 10): round(float(curve[i]), 3) for i in best},
              f"above half {half.min():.0f} to {half.max():.0f} nm")  # fmt: skip
    for kind, values in boxes.items():
        best = [int(shifts[v.argmax()] / 10) for v in values]
        print(kind, "best per volume (nm)", dict(zip(names, best, strict=True)))

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "shift_angstrom": shifts.tolist(),
        "MM in LM": {k: v.tolist() for k, v in curves.items()},
        "boxes": {
            k: dict(zip(names, [x.tolist() for x in v], strict=True))
            for k, v in boxes.items()
        },
    }
    (args.out / "profiles.json").write_text(json.dumps(report) + "\n")
    figure = Figure(figsize=(13, 5), layout="constrained")
    for axes, data, title in zip(
        figure.subplots(1, 2), (curves, means),
        ("MM in LM", "Boxes of the 14 HM volumes, averaged"), strict=True,
    ):  # fmt: skip
        for (label, curve), colour in zip(
            data.items(), (BLUE, ORANGE, AQUA), strict=True
        ):
            axes.plot(shifts / 10, curve, color=colour, linewidth=2, label=label)
        axes.axvline(0, color="#666666", linewidth=0.8)
        axes.set_title(title, loc="left", fontsize=12)
        axes.set(xlabel="shift in depth from the stored placement (nm)",
                 ylabel="correlation")  # fmt: skip
        axes.grid(color="#e6e6e6", linewidth=0.8)
        axes.spines[["top", "right"]].set_visible(False)
        axes.legend(frameon=False)
    figure.savefig(args.out / "depth_profile.png", dpi=150)


if __name__ == "__main__":
    main()
