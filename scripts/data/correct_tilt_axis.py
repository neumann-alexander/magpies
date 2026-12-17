"""Measure how far WARP's tilt axis is misplaced and write a corrected alignment.

Usage: correct_tilt_axis.py SERIES.xml STACK.st OUT.xml --centre X Y Z --width W
       --depth D --range R --step S     (all in Å, from the centre of the volume)

Repeats the measurement with quarters of the area and with every second tilt, to show
how certain it is.
"""

import argparse
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from magpies.io.mrc import read_volume
from magpies.tilt_axis import TiltSeries, axis_offset, moved_axis


def binned(images, factor):
    """Cut away fine detail in Fourier space, which keeps the first pixel in place."""
    if factor == 1:
        return images
    size = images.shape[-1]
    keep = size // factor
    if keep * factor != size or keep % 2:
        raise ValueError(f"{size} pixels cannot be binned by {factor}")
    start = (size - keep) // 2
    spectrum = torch.fft.fftshift(torch.fft.fft2(images), dim=(1, 2))
    spectrum = spectrum[:, start : start + keep, start : start + keep]
    return torch.fft.ifft2(torch.fft.ifftshift(spectrum, dim=(1, 2))).real


def read(xml, stack, factor):
    text = Path(xml).read_text(encoding="utf-8-sig")
    angles, axis, x, y = (
        np.array(re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)[1].split(), float)
        for tag in ("Angles", "AxisAngle", "AxisOffsetX", "AxisOffsetY")
    )
    images = read_volume(stack)
    if len(images.data) != len(angles):
        raise ValueError(f"{len(images.data)} images but {len(angles)} tilts")
    data = torch.as_tensor(np.array(images.data, np.float32))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    shifts = np.stack([x, y], axis=1)
    return TiltSeries(
        binned(data.to(device), factor),
        float(images.voxel_size[0]) * factor,
        angles,
        axis[0],
        shifts,
    )


def write(xml, out, shifts):
    text = Path(xml).read_text(encoding="utf-8-sig")
    for tag, values in zip(("AxisOffsetX", "AxisOffsetY"), shifts.T, strict=True):
        lines = "\n".join(f"{v:.5f}" for v in values)
        text, count = re.subn(
            rf"<{tag}>.*?</{tag}>", f"<{tag}>{lines}</{tag}>", text, flags=re.S
        )
        if count != 1:
            raise ValueError(f"{tag} found {count} times in {xml}")
    Path(out).write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("stack", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--centre", type=float, nargs=3, default=(0, 0, 0))
    parser.add_argument("--width", type=float, required=True)
    parser.add_argument("--depth", type=float, required=True)
    parser.add_argument("--range", type=float, required=True)
    parser.add_argument("--step", type=float, required=True)
    parser.add_argument("--bin", type=int, default=1)
    args = parser.parse_args()

    series = read(args.xml, args.stack, args.bin)
    half = args.width / 2
    x, y = (c + np.arange(-half, half, series.pixel_size) for c in args.centre[:2])
    spacing = args.depth / 40
    z = args.centre[2] + np.arange(-args.depth / 2, args.depth / 2, spacing)

    coarse = np.arange(-args.range, args.range + 1, args.step)
    first, sharpness = axis_offset(series, x, y, z, coarse)
    print("sharpness", dict(zip(coarse.tolist(), sharpness.round(3), strict=True)))
    near = first + np.arange(-2, 2.01, 0.25) * args.step
    offset, _ = axis_offset(series, x, y, z, near)
    print(f"whole area: {offset:.0f} Å")

    middle = len(x) // 2
    parts = [
        axis_offset(series, a, b, z, near)[0]
        for a in (x[:middle], x[middle:])
        for b in (y[:middle], y[middle:])
    ]
    print("quarters (low/high x, low/high y):", np.round(parts).tolist())
    tilts = []
    for first in (0, 1):
        half_series = replace(
            series,
            images=series.images[first::2],
            angles_deg=series.angles_deg[first::2],
            shifts=series.shifts[first::2],
        )
        tilts.append(axis_offset(half_series, x, y, z, near)[0])
    print("every second tilt:", np.round(tilts).tolist())
    write(args.xml, args.out, moved_axis(series, offset).shifts)


if __name__ == "__main__":
    main()
