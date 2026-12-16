"""Pick the same features in an HM volume and in the deep MM volume by hand.

Opens one window per volume, in voxel indices. MM
starts near the registered place, without showing it. Point n in one window belongs to
point n in the other. "Save" writes the CSV for landmark_error.py.
"""

import argparse
from pathlib import Path

import napari
import numpy as np
from magicgui.widgets import Label, PushButton

from magpies.landmarks import write_picked
from magpies.pyramid import open_pyramid
from magpies.scene import Result, Scene


def window(title, image):
    viewer = napari.Viewer(title=title)
    middle = np.asarray(image[image.shape[0] // 2])
    viewer.add_image(
        image, name=title, contrast_limits=np.percentile(middle, (0.5, 99.5))
    )
    points = viewer.add_points(
        ndim=3, name="landmarks", size=8, face_color="transparent",
        border_color="yellow", out_of_slice_display=False,
    )  # fmt: skip
    points.mode = "add"
    return viewer, points


def open_windows(scene, result, volume, images, out):
    name = "HM_" + volume
    hm, mm = (open_pyramid(scene.volumes[n].images[images]) for n in (name, "MM"))
    hm_viewer, hm_points = window(name, hm.levels[0])
    mm_viewer, mm_points = window("MM", mm.levels[0])
    middle = (np.array(hm.levels[0].shape)[::-1] - 1) / 2 * hm.voxel_size
    place = result.transforms[name, "MM"].apply([middle])[0] / mm.voxel_size
    hm_viewer.dims.set_point(0, hm.levels[0].shape[0] // 2)
    mm_viewer.dims.set_point(0, round(place[2]))
    mm_viewer.camera.center = (place[1], place[0])
    mm_viewer.camera.zoom = 4

    button, status = PushButton(text="Save"), Label(value="")

    def save():
        try:
            write_picked(out, hm_points.data, mm_points.data)
            status.value = f"{len(hm_points.data)} pairs saved"
        except ValueError as problem:
            status.value = f"Not saved: {problem}"

    def number(_=None):
        for points in (hm_points, mm_points):
            points.text = {
                "string": [str(i + 1) for i in range(len(points.data))],
                "color": "yellow", "anchor": "upper_left",
            }  # fmt: skip
        status.value = f"{len(hm_points.data)} in HM, {len(mm_points.data)} in MM"

    for points in (hm_points, mm_points):
        points.events.data.connect(number)
    button.clicked.connect(save)
    for widget in (button, status):
        mm_viewer.window.add_dock_widget(widget, area="right")
    return hm_viewer, mm_viewer, hm_points, mm_points, button, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="scene_deep.json")
    parser.add_argument("result", type=Path, help="registered_thick.json")
    parser.add_argument("volume", help="HM volume, such as 003")
    parser.add_argument("out", type=Path, help="CSV file to write")
    parser.add_argument("--images", default="IsoNet", help="or 'before IsoNet'")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists already")
    scene, result = Scene.load(args.scene), Result.load(args.result)
    windows = open_windows(scene, result, args.volume, args.images, args.out)
    napari.run()
    del windows  # kept until here, so that the callbacks stay alive


if __name__ == "__main__":
    main()
