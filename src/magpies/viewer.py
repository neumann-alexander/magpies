"""napari viewer: all volumes of a scene in one coordinate system.

See docs/viewer.md.
"""

import argparse
from functools import cache
from pathlib import Path

import napari
import numpy as np
from magicgui.widgets import CheckBox, ComboBox, Container, Label
from vispy.gloo import gl

from magpies.cache import CachedLevel
from magpies.checkerboard import filtered_pair, tiles
from magpies.geometry import Similarity
from magpies.pyramid import Pyramid, open_pyramid
from magpies.reslice import outline, reslice
from magpies.scene import Result, Scene

DRAW_ORDER = ["LM", "MM", "HM"]
TILES = 5
MATCHED, FULL = "matched (fair comparison)", "full (each at its own detail)"
REGISTERED_TO, REFERENCE = "volume it is registered to", "reference volume"
COLOURS = {"LM": "white", "MM": "orange", "HM": "cyan"}


class SceneViewer:
    """Shows one result and one reconstruction at a time; both can be switched."""

    def __init__(self, scene: Scene, results: list[Result]):
        self.scene = scene
        self.results = {result.name: result for result in results}
        self.viewer = napari.Viewer(title="Magpies", ndisplay=2)
        # Right-handed, seen from +z with y up, as IMOD shows tomograms.
        self.viewer.camera.orientation = ("towards", "up", "right")
        self.viewer.scale_bar.visible = True

        self.result = ComboBox(label="Result", choices=list(self.results))
        self.reconstruction = ComboBox(
            label="Reconstruction", choices=scene.reconstructions
        )
        self.volume = ComboBox(label="Go to", choices=list(scene.volumes))
        self.overlay = CheckBox(text="Colour overlay (HM green, rest magenta)")
        self.overlay.changed.connect(self.colour)
        self.board = CheckBox(text="Checkerboard of the Go to volume")
        self.board.changed.connect(self.show_board)
        self.partner = ComboBox(
            label="Compare with",
            choices=[REGISTERED_TO, f"{REFERENCE} ({scene.reference})"],
        )
        self.partner.changed.connect(self.show_board)
        self.detail = ComboBox(label="Detail", choices=[MATCHED, FULL])
        self.detail.changed.connect(self.show_board)
        self.note = Label(value="")
        self.result.changed.connect(self.show)
        self.reconstruction.changed.connect(self.show)
        self.volume.changed.connect(self.go_to)
        self.controls = Container(
            widgets=[
                self.result,
                self.reconstruction,
                self.volume,
                self.overlay,
                self.board,
                self.partner,
                self.detail,
                self.note,
            ]
        )
        self.viewer.window.add_dock_widget(self.controls, name="Magpies", area="right")
        self.show()
        self.go_to(scene.reference)

    def show(self, _=None) -> None:
        """Place every volume by the chosen result, keeping the current view."""
        hidden = {layer.name for layer in self.viewer.layers if not layer.visible}
        camera = self.viewer.camera.center, self.viewer.camera.zoom
        point = self.viewer.dims.point

        # Old layers go last: an empty viewer would forget its z slider.
        old = list(self.viewer.layers)
        for layer in old:
            layer.name = "replaced"
        self.centres = {}
        result = self.results[self.result.value]
        outlines, names, colours, missing = [], [], [], []
        for name, volume in sorted(
            self.scene.volumes.items(), key=lambda v: DRAW_ORDER.index(v[1].level)
        ):
            if result.to_reference(name, self.scene.reference) is None:
                missing.append(name)
                continue
            pyramid, transform = self._placed(name)
            view = reslice(pyramid, transform)
            self.viewer.add_image(
                view.levels,
                multiscale=True,
                name=name,
                scale=view.scale,
                translate=view.translate,
                units=("angstrom",) * 3,
                contrast_limits=_contrast_limits(pyramid.levels[0]),
                colormap="gray",
                blending="translucent",
                interpolation2d="linear",
                visible=name not in hidden,
            )
            corners = outline(pyramid.levels[0].shape, pyramid.voxel_size, transform)
            self.centres[name] = corners.mean(axis=0), np.ptp(corners, axis=0)
            outlines.append(corners[:, 1::-1])
            names.append(name)
            colours.append(COLOURS[volume.level])
        self.viewer.add_shapes(
            outlines,
            shape_type="polygon",
            name="outlines",
            edge_color=colours,
            face_color="transparent",
            edge_width=40,
            features={"name": names},
            text={
                "string": "{name}",
                "color": "yellow",
                "anchor": "upper_left",
                "size": 10,
            },
            units=("angstrom",) * 2,
            visible="outlines" not in hidden,
        )
        for layer in old:
            self.viewer.layers.remove(layer)
        self.colour()
        self.viewer.dims.axis_labels = ("z", "y", "x")
        wanted = self.reconstruction.value
        notes = [
            f"{name} has no {wanted} version:\nshowing {v.available(wanted)}"
            for name, v in self.scene.volumes.items()
            if name in names and v.available(wanted) != wanted
        ]
        if missing:
            notes.append("No position, not shown:\n" + ", ".join(missing))
        self.shown_note = "\n".join(notes)
        if old:
            self.viewer.camera.center, self.viewer.camera.zoom = camera
            self.viewer.dims.point = point
        self.show_board()

    def colour(self, _=None) -> None:
        """In the overlay, matching structures turn grey and misplaced ones do not."""
        for name in self.centres:
            layer = self.viewer.layers[name]
            high = self.scene.volumes[name].level == "HM"
            if self.overlay.value:
                layer.colormap = "green" if high else "magenta"
                layer.blending = "additive" if high else "translucent"
            else:
                layer.colormap, layer.blending = "gray", "translucent"

    def go_to(self, name: str) -> None:
        """Centre on a volume at its mid-depth and fill the canvas with it."""
        self.show_board()
        if name not in self.centres:
            return
        (x, y, z), (width, height, _) = self.centres[name]
        self.viewer.dims.set_point(0, z)
        self.viewer.camera.center = (z, y, x)
        canvas = self.viewer.window._qt_viewer.canvas.size
        self.viewer.camera.zoom = 0.9 * min(canvas[0] / height, canvas[1] / width)

    def show_board(self, _=None) -> None:
        """Alternate tiles of the chosen volume and the one to compare it with."""
        for name in ("checkerboard", "tile edges"):
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)
        moving, result = self.volume.value, self.results[self.result.value]
        direct = self.partner.value == REGISTERED_TO
        fixed = result.partner(moving, None if direct else self.scene.reference)
        self.note.value = self.shown_note
        if not self.board.value:
            return
        if fixed == moving or not {moving, fixed} <= self.centres.keys():
            self.note.value += f"\nNo checkerboard: nothing to compare {moving} with"
            return
        around, around_to_reference = self._placed(fixed)
        pair = filtered_pair(
            *self._placed(moving),
            around,
            around_to_reference,
            depth=5 * around.voxel_size[2],
            matched=self.detail.value == MATCHED,
        )
        self.viewer.add_image(
            tiles(pair, TILES),
            name="checkerboard",
            scale=pair.scale,
            translate=pair.translate,
            units=("angstrom",) * 3,
            contrast_limits=(-2.5, 2.5),
            colormap="gray",
            interpolation2d="linear",
        )
        start = (pair.translate - pair.scale / 2)[1:]
        size = np.array(pair.high.shape[1:]) * pair.scale[1:]
        edges = [
            start + size * np.array(ends) / TILES
            for k in range(TILES + 1)
            for ends in ([(k, 0), (k, TILES)], [(0, k), (TILES, k)])
        ]
        self.viewer.add_shapes(
            edges,
            shape_type="line",
            name="tile edges",
            edge_color="cyan",
            edge_width=size.max() / 800,
            opacity=0.5,
            units=("angstrom",) * 2,
        )

    def _placed(self, name: str) -> tuple[Pyramid, Similarity]:
        result = self.results[self.result.value]
        volume = self.scene.volumes[name]
        path = volume.images[volume.available(self.reconstruction.value)]
        return _open(path), result.to_reference(name, self.scene.reference)


@cache
def _open(path: Path) -> Pyramid:
    pyramid = open_pyramid(path)
    levels = [CachedLevel(level) for level in pyramid.levels]
    return Pyramid(levels, pyramid.voxel_size)


@cache
def _contrast_limits(level) -> tuple[float, float]:
    """Percentiles of the central region, which avoids the empty borders."""
    z, y, x = (n // 2 for n in level.shape)
    sample = level[z : z + 1, max(y - 256, 0) : y + 256, max(x - 256, 0) : x + 256]
    low, high = np.percentile(sample, (0.5, 99.5))
    return float(low), float(high)


def renderer() -> str:
    """The device that draws; "llvmpipe" means slow software rendering."""
    return gl.glGetParameter(gl.GL_RENDERER)


def show(scene: Path, results: list[Path]) -> None:
    """Open a scene and wait until its window is closed."""
    # Keep the object: the panel holds only weak references to its methods.
    shown = SceneViewer(Scene.load(scene), [Result.load(path) for path in results])
    print(f"Drawing with: {renderer()}", flush=True)
    napari.run()
    del shown


def main() -> None:
    parser = argparse.ArgumentParser(description="Open a scene in napari.")
    parser.add_argument("scene", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    show(args.scene, args.results)


if __name__ == "__main__":
    main()
