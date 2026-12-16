"""Static 2D map: where every higher-magnification volume landed."""

import argparse
from os import PathLike
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from magpies.pyramid import open_pyramid
from magpies.reslice import outline
from magpies.scene import Result, Scene

COLOURS = {"MM": "#ffb000", "HM": "#00c8ff"}


def draw_overview(scene: Scene, result: Result, path: str | PathLike[str]) -> list[str]:
    """Write the map as an image; return the volumes that have no transform."""
    reference = open_pyramid(next(iter(scene.volumes[scene.reference].images.values())))
    coarse = reference.levels[-1]
    projection = np.mean(coarse[:], axis=0)
    size = reference.voxel_size * 2 ** (len(reference.levels) - 1)
    height, width = np.array(projection.shape) * size[1::-1] / 1e4

    figure = Figure(figsize=(9, 9 * height / width + 0.6), layout="constrained")
    axes = figure.add_subplot()
    low, high = np.percentile(projection, (1, 99))
    # y points up, as in napari's and IMOD's view of [z, y, x] data from +z.
    axes.imshow(
        projection,
        cmap="gray",
        vmin=low,
        vmax=high,
        origin="lower",
        extent=(0, width, 0, height),
    )
    missing = []
    for name, volume in scene.volumes.items():
        if name == scene.reference:
            continue
        transform = result.to_reference(name, scene.reference)
        if transform is None:
            missing.append(name)
            continue
        pyramid = open_pyramid(next(iter(volume.images.values())))
        corners = outline(pyramid.levels[0].shape, pyramid.voxel_size, transform)
        closed = np.vstack([corners, corners[:1]])[:, :2] / 1e4
        colour = COLOURS[volume.level]
        axes.plot(*closed.T, color=colour, linewidth=1.5)
        axes.annotate(
            name,
            closed[closed[:, 1].argmax()],
            color="black",
            fontsize=8,
            ha="center",
            va="bottom",
            xytext=(0, 4),
            textcoords="offset points",
            bbox={"facecolor": colour, "edgecolor": "none", "pad": 1.5},
        )
    title = f"{scene.reference} with result “{result.name}”"
    if missing:
        title += f"\nnot placed: {', '.join(missing)}"
    axes.set(title=title, xlabel="x (µm)", ylabel="y (µm)")
    figure.savefig(path, dpi=200)
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the 2D overview map.")
    parser.add_argument("scene", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    missing = draw_overview(
        Scene.load(args.scene), Result.load(args.result), args.image
    )
    if missing:
        print(f"not placed: {', '.join(missing)}")


if __name__ == "__main__":
    main()
