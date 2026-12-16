"""Show why the depth of MM in LM is hard to fix: features bend into arcs in depth.

Draws both volumes from the side, measures how features drift sideways from slice to
slice, and matches fine and large structures separately at every depth. Unlike
depth_profile_in_low_mag.py, MM may move sideways by 8 LM voxels, since along an arc a
shift in depth goes with one in x.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from measure_link_errors import load, placements
from scipy.ndimage import gaussian_filter

from magpies.geometry import Similarity
from magpies.resample import resample

BLUE, ORANGE = "#257de0", "#f47230"
HALF = 160  # LM voxels from the centre of MM to each side
SIDEWAYS = 8  # LM voxels
BANDS = {"fine": (0.7, 1.5), "large": (3, 6)}  # Gaussian sd, LM voxels
DRIFT_STEP = 3  # slices


def band(volume, fine, coarse, sample):
    """Band-pass in x and y only, so that the filter makes no ripples in depth."""
    image = gaussian_filter(volume, (0, fine, fine))
    image -= gaussian_filter(volume, (0, coarse, coarse))
    return np.clip(image, *np.percentile(image[sample], (1, 99)))  # ice crystals


def drift(volume):
    """Sideways (y, x) shift per slice between slices DRIFT_STEP apart."""
    spectra = np.fft.rfft2(volume)
    shifts = []
    for a, b in zip(spectra, spectra[DRIFT_STEP:], strict=False):
        match = np.fft.fftshift(np.fft.irfft2(np.conj(a) * b, s=volume.shape[1:]))
        peak = np.array(np.unravel_index(match.argmax(), match.shape))
        around = [[match[tuple(peak + k * e)] for k in (-1, 0, 1)]
                  for e in np.eye(2, dtype=int)]  # fmt: skip
        exact = [(a - c) / (2 * (a - 2 * b + c)) for a, b, c in around]
        shifts.append((peak - HALF + exact) / DRIFT_STEP)
    return np.array(shifts)


def depth_profile(moving, fixed, sample, shifts):
    """Best correlation at each depth, and the sideways (y, x) shift it needs."""
    cut = moving[sample]
    spectrum, scores, sideways = np.conj(np.fft.rfft2(cut)), [], []
    near = slice(HALF - SIDEWAYS, HALF + SIDEWAYS + 1)
    for shift in shifts:
        other = fixed[sample.start + shift : sample.stop + shift]
        match = np.fft.irfft2((spectrum * np.fft.rfft2(other)).sum(0), s=cut.shape[1:])
        match = np.fft.fftshift(match)[near, near]
        scores.append(match.max() / np.sqrt((cut**2).sum() * (other**2).sum()))
        sideways.append(np.unravel_index(match.argmax(), match.shape))
    return np.array(scores), np.array(sideways) - SIDEWAYS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lm", type=Path, required=True)
    parser.add_argument("--slices", type=int, nargs=2, default=(420, 600))
    parser.add_argument("--sample", type=int, nargs=2, default=(478, 516))
    parser.add_argument("--mm", type=Path, required=True)
    parser.add_argument("--mm-in-lm", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="figure")
    args = parser.parse_args()
    first = args.slices[0]

    lm, voxel = load(args.lm, args.slices)
    raw, mm_voxel = load(args.mm)
    cut = Similarity.from_parameters(translation=(0, 0, -first * voxel[2]))
    to_lm = cut @ next(iter(placements(args.mm_in_lm).values()))
    middle = (np.array(raw.shape)[::-1] - 1) / 2 * mm_voxel
    x, y, _ = (to_lm.apply([middle])[0] / voxel).round().astype(int)
    box = (slice(None), slice(y - HALF, y + HALF), slice(x - HALF, x + HALF))
    smooth = torch.from_numpy(gaussian_filter(np.asarray(raw, np.float32), 1.5))
    mm = resample(smooth, mm_voxel, lm.shape, voxel, to_lm.inverse())
    volumes = {n: np.asarray(v, np.float32)[box] for n, v in (("LM", lm), ("MM", mm))}
    sample = slice(args.sample[0] - first, args.sample[1] - first)
    nm = voxel[2] / 10

    figure = Figure(figsize=(13, 8), layout="constrained")
    grid = figure.add_gridspec(2, 2, height_ratios=(1, 1.1))
    for column, (name, volume) in enumerate(volumes.items()):
        view = gaussian_filter(volume, 1) - gaussian_filter(volume, 6)
        view = view[sample.start - 13 : sample.stop + 34, HALF - 62 : HALF - 57].mean(1)
        low = args.sample[0] - 13
        axes = figure.add_subplot(grid[0, column])
        spread = 3 * view[13:-34].std()
        axes.imshow(view, cmap="gray", vmin=-spread, vmax=spread, origin="lower",
                    extent=(0, 2 * HALF, low, low + len(view)))  # fmt: skip
        axes.set_title(f"{name} from the side", loc="left", fontsize=12)
        axes.set(xlabel="x (LM voxels of 14 nm)", ylabel="LM slice")

    drifts = figure.add_subplot(grid[1, 0])
    for (name, volume), colour in zip(volumes.items(), (BLUE, ORANGE), strict=True):
        moved = drift(band(volume, 1, 4, sample)[sample])
        slices = args.sample[0] + DRIFT_STEP / 2 + np.arange(len(moved))
        drifts.plot(slices, moved[:, 1], color=colour, linewidth=2, label=name)
        print(name, "drift in x per slice", moved[::4, 1].round(2).tolist(),
              "in y", moved[::4, 0].round(2).tolist())  # fmt: skip
    drifts.axhline(0, color="#666666", linewidth=0.8)
    drifts.set_title("Features drift in opposite directions", loc="left", fontsize=12)
    drifts.set(xlabel="LM slice", ylabel="drift in x per slice (LM voxels)")

    profiles = figure.add_subplot(grid[1, 1])
    shifts = np.arange(-30, 41)
    for (name, sds), colour in zip(BANDS.items(), (BLUE, ORANGE), strict=True):
        moving, fixed = (band(volumes[n], *sds, sample) for n in ("MM", "LM"))
        scores, sideways = depth_profile(moving, fixed, sample, shifts)
        best, stored = scores.argmax(), np.flatnonzero(shifts == 0)[0]
        near = shifts[scores > 0.95 * scores[best]] * nm
        print(f"{name}: best {shifts[best] * nm:+.0f} nm, sideways (y, x)",
              (sideways[best] * nm).tolist(), f"nm, score {scores[best]:.3f},",
              f"at the stored depth {scores[stored]:.3f},",
              f"within 5 % from {near.min():.0f} to {near.max():.0f} nm")  # fmt: skip
        label = f"{name} structures"
        profiles.plot(shifts * nm, scores, color=colour, linewidth=2, label=label)
    profiles.axvline(0, color="#666666", linewidth=0.8)
    profiles.set_ylim(0)
    profiles.set_title("Match of MM with LM", loc="left", fontsize=12)
    profiles.set(xlabel="shift in depth from the stored placement (nm)",
                 ylabel="correlation")  # fmt: skip
    for axes in (drifts, profiles):
        axes.grid(color="#e6e6e6", linewidth=0.8)
        axes.spines[["top", "right"]].set_visible(False)
        axes.legend(frameon=False)
    figure.savefig(args.out, dpi=150)


if __name__ == "__main__":
    main()
