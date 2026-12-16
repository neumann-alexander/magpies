import numpy as np
import pytest

from magpies.io.mdoc import read_tilt_series

HEADER = """PixelSpacing = 10.95
Voltage = 300
ImageFile = example.mrc
ImageSize = 4096 4096
DataMode = 1

[T = SerialEM: Example microscope          01-Jan-26  12:00:00    ]

[T =     Tilt axis angle = 84.1, binning = 1  spot = 6  camera = 2]
"""

SECTION = """
[ZValue = {z}]
TiltAngle = {tilt}
StagePosition = {stage}
StageZ = -54.5
Magnification = 11500
PixelSpacing = 10.95
Defocus = -46.0
ImageShift = {shift}
RotationAngle = 174.08
"""


@pytest.fixture
def mdoc(tmp_path):
    path = tmp_path / "example.mrc.mdoc"
    sections = [
        SECTION.format(z=0, tilt=-12.0, stage="632.0 -180.0", shift="-1.5 0.4"),
        SECTION.format(z=1, tilt=0.01, stage="632.5 -180.5", shift="-1.6 0.3"),
        SECTION.format(z=2, tilt=3.0, stage="633.0 -181.0", shift="-1.7 0.2"),
    ]
    path.write_text(HEADER + "".join(sections))
    return path


def test_series_level_values(mdoc):
    series = read_tilt_series(mdoc)
    assert series.pixel_size == pytest.approx(10.95)
    assert series.image_size == (4096, 4096)
    assert series.tilt_axis_deg == pytest.approx(84.1)


def test_per_image_values_keep_the_recorded_order(mdoc):
    series = read_tilt_series(mdoc)
    np.testing.assert_allclose(series.tilt_deg, [-12.0, 0.01, 3.0])
    np.testing.assert_allclose(series.stage_um[0], [632.0, -180.0])
    np.testing.assert_allclose(series.stage_z_um, [-54.5] * 3)
    np.testing.assert_allclose(series.image_shift_um[2], [-1.7, 0.2])


def test_untilted_image_is_the_one_closest_to_zero(mdoc):
    assert read_tilt_series(mdoc).untilted == 1


def test_missing_tilt_axis_is_rejected(tmp_path, mdoc):
    path = tmp_path / "broken.mdoc"
    path.write_text(mdoc.read_text().replace("Tilt axis angle", "Something else"))
    with pytest.raises(ValueError, match="tilt axis"):
        read_tilt_series(path)
