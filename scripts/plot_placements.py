"""Show every registered volume next to the part of MM it was registered to."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from magpies.geometry import Similarity
from magpies.pictures import TILES, checkerboard, matched_pictures

COLUMNS = 7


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
    columns = min(COLUMNS, len(run["results"]))
    rows = int(np.ceil(len(run["results"]) / columns))
    pairs, pair_axes = grid(2 * rows, columns)
    boards, board_axes = grid(rows, columns)
    for index, result in enumerate(run["results"]):
        row, column = divmod(index, columns)
        transform = Similarity(np.array(result["transform"]))
        high, medium = matched_pictures(result["hm"], run["mm"], transform)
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
