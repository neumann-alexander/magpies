"""Show every registered volume next to the part of MM it was registered to."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from magpies.geometry import Similarity
from magpies.io.mrc import read_volume
from magpies.preprocess import bandpass, fourier_resample
from magpies.resample import resample

COLUMNS = 7
TILES = 5


def load(path):
    volume = read_volume(path)
    return torch.as_tensor(np.array(volume.data, dtype=np.float32)), volume.voxel_size


def picture(volume, voxel):
    """Band-passed depth projection; a spread of one makes pictures comparable."""
    longest, shortest = 30 * voxel[0], 2.5 * voxel[0]
    image = bandpass(volume.mean(0), voxel[:2], longest, shortest).numpy()
    return image / image.std()


def checkerboard(hm, mm):
    """HM in every other tile, MM in between."""
    y, x = (np.arange(n) * TILES // n for n in hm.shape)
    return np.where((y[:, None] + x) % 2 == 0, hm, mm)


def grid(rows, columns):
    size = 2.6 if columns > 2 else 8.0
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(size * columns, 1.06 * size * rows),
        layout="constrained",
        squeeze=False,
    )
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    return figure, axes


def show(axis, image):
    axis.imshow(image, cmap="gray", vmin=-3, vmax=3, origin="lower")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path, help="from register_volumes.py")
    parser.add_argument("out", type=Path, help="folder for the pictures")
    args = parser.parse_args()
    run = json.loads(args.registration.read_text())
    mm, mm_voxel = load(run["mm"])
    columns = min(COLUMNS, len(run["results"]))
    rows = int(np.ceil(len(run["results"]) / columns))
    pairs, pair_axes = grid(2 * rows, columns)
    boards, board_axes = grid(rows, columns)
    for index, result in enumerate(run["results"]):
        row, column = divmod(index, columns)
        hm, hm_voxel = fourier_resample(*load(result["hm"]), mm_voxel[0])
        transform = Similarity(np.array(result["transform"]))
        part = resample(mm, mm_voxel, hm.shape, hm_voxel, transform)
        high, medium = picture(hm, hm_voxel), picture(part, hm_voxel)
        show(pair_axes[2 * row, column], high)
        show(pair_axes[2 * row + 1, column], medium)
        board = board_axes[row, column]
        show(board, checkerboard(high, medium))
        size = len(high)
        for edge in np.arange(1, TILES) * size / TILES - 0.5:
            board.axhline(edge, color="#f47230", linewidth=0.5)
            board.axvline(edge, color="#f47230", linewidth=0.5)
        name = Path(result["hm"]).name.split("_ts_")[1][:3]
        for axis in (pair_axes[2 * row, column], board):
            axis.set_title(name, fontsize=11)
    for row in range(rows):
        pair_axes[2 * row, 0].set_ylabel("Higher mag")
        pair_axes[2 * row + 1, 0].set_ylabel("Lower mag, same place")
    pairs.suptitle("Each volume above the place it was registered to (depth averages)")
    boards.suptitle(
        "Both volumes in alternating tiles, higher mag in the corners:\n"
        "structures should continue across the lines"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    pairs.savefig(args.out / "placements.png", dpi=130)
    boards.savefig(args.out / "checkerboards.png", dpi=200)


if __name__ == "__main__":
    main()
