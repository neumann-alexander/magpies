"""Estimate the errors of HM in MM and of MM in LM, for chain_to_low_mag.py.

MM in LM: patches as large as an HM volume are matched again. Their common rotation and
scale give the lever arm, what remains gives the error of the position. Both are widened
by the difference to a second registration, made from the IsoNet volumes.

HM in MM: x and y from the distance to the positions predicted from image shift, depth
from the difference to a second registration. The same error is used for every volume.

All placements are outputs of register_volumes.py, for the same moving volumes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from magpies.geometry import Similarity
from magpies.io.mrc import read_volume
from magpies.preprocess import bandpass, fourier_resample
from magpies.resample import volume_centre
from magpies.residuals import fit_small_similarity, patch_shifts

DETAIL = (2800.0, 350.0)  # Å, longest and shortest structures used for the patches
PATCH_VOXEL = 70.0  # Å


def placements(path) -> dict[str, Similarity]:
    return {
        Path(r["hm"]).name[11:14]: Similarity(np.array(r["transform"]))
        for r in json.loads(Path(path).read_text())["results"]
    }


def in_plane_spreads(path) -> dict[str, float | None]:
    """spread.in_plane in Å by volume; None if a result does not carry it."""
    return {
        Path(r["hm"]).name[11:14]: r.get("spread", {}).get("in_plane")
        for r in json.loads(Path(path).read_text())["results"]
    }


def load(path, slices=None):
    volume = read_volume(path)
    data = volume.data if slices is None else volume.data[slice(*slices)]
    data = torch.as_tensor(np.array(data, dtype=np.float32))
    return (data - data.mean()) / data.std(), np.asarray(volume.voxel_size, float)


def low_mag_link(args) -> dict:
    stored, repeat = (
        next(iter(placements(p).values())) for p in (args.mm_in_lm, args.mm_repeat)
    )
    lm, lm_voxel = load(args.lm, args.slices)
    mm, mm_voxel = load(args.mm)
    centre = volume_centre(mm.shape, mm_voxel)
    mm, mm_voxel = fourier_resample(mm, mm_voxel, PATCH_VOXEL)
    cut = Similarity.from_parameters(translation=(0, 0, -args.slices[0] * lm_voxel[2]))
    points, shifts, clear = patch_shifts(
        bandpass(mm, mm_voxel, *DETAIL, pad_depth=True),
        mm_voxel,
        bandpass(lm, lm_voxel, *DETAIL, pad_depth=True),
        lm_voxel,
        cut @ stored,
    )
    left = fit_small_similarity(points[clear], shifts[clear])
    moved = repeat.apply([centre])[0] - stored.apply([centre])[0]
    corners = np.concatenate([np.diag(centre), -np.diag(centre)]) + centre
    change = fit_small_similarity(
        stored.apply(corners), repeat.apply(corners) - stored.apply(corners)
    )
    local = left.residuals.T @ left.residuals / len(left.residuals)
    return {
        "covariance": (
            local + np.outer(left.shift, left.shift) + np.outer(moved, moved)
        ).tolist(),
        "rotation_sd_deg": np.hypot(left.rotation_deg, change.rotation_deg).tolist(),
        "scale_sd": float(np.hypot(left.scale, change.scale)),
        "details": {
            "clear_patches": int(clear.sum()),
            "patches": len(clear),
            "local_rms": np.sqrt(np.diag(local)).tolist(),
            "common_shift": left.shift.tolist(),
            "common_rotation_deg": left.rotation_deg.tolist(),
            "common_scale": left.scale,
            "repeat_shift": moved.tolist(),
            "repeat_rotation_deg": change.rotation_deg.tolist(),
            "repeat_scale": change.scale,
        },
    }


def medium_mag_link(args) -> dict:
    stored, repeat = placements(args.hm_in_mm), placements(args.hm_repeat)
    centre = [volume_centre(args.hm_shape, args.hm_voxel)]
    predicted = json.loads(args.image_shift.read_text())["volumes"]
    at = {name: t.apply(centre)[0] for name, t in stored.items()}
    by_shift = {
        n: (p - np.array(predicted["ts_" + n]["predicted_angstrom"] + [p[2]]))[:2]
        for n, p in at.items()
        if n not in args.shift_exclude
    }
    by_repeat = {
        n: repeat[n].apply(centre)[0] - p
        for n, p in at.items()
        if n not in args.repeat_exclude
    }

    def mean_square(differences):
        return np.square(list(differences.values())).mean(0)

    variance = [*mean_square(by_shift), mean_square(by_repeat)[2]]
    return {
        "covariance": np.diag(variance).tolist(),
        "details": {
            "image_shift_rms": np.sqrt(mean_square(by_shift)).tolist(),
            "repeat_rms": np.sqrt(mean_square(by_repeat)).tolist(),
            "image_shift_differences": {n: d.tolist() for n, d in by_shift.items()},
            "repeat_differences": {n: d.tolist() for n, d in by_repeat.items()},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lm", type=Path, required=True)
    parser.add_argument("--slices", type=int, nargs=2, default=(390, 590))
    parser.add_argument("--mm", type=Path, required=True)
    parser.add_argument("--mm-in-lm", type=Path, required=True)
    parser.add_argument("--mm-repeat", type=Path, required=True)
    parser.add_argument("--hm-in-mm", type=Path, required=True)
    parser.add_argument("--hm-repeat", type=Path, required=True)
    parser.add_argument("--hm-shape", type=int, nargs=3, default=(68, 552, 552))
    parser.add_argument("--hm-voxel", type=float, nargs=3, default=(11.0, 11.0, 11.0))
    parser.add_argument(
        "--image-shift", type=Path, required=True, help="from predict_positions.py"
    )
    parser.add_argument(
        "--shift-exclude", nargs="*", default=["001"], help="displaced first image"
    )
    parser.add_argument(
        "--repeat-exclude", nargs="*", default=["010"], help="fits two depths"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    errors = {"MM in LM": low_mag_link(args), "HM in MM": medium_mag_link(args)}
    args.out.write_text(json.dumps(errors, indent=1) + "\n")
    for name, error in errors.items():
        sd = np.sqrt(np.diag(error["covariance"])).round(1)
        print(name, "sd of the position in Å", sd)
        for key, value in error["details"].items():
            if not isinstance(value, dict):
                print("   ", key, np.round(value, 5))


if __name__ == "__main__":
    main()
