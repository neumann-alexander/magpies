import numpy as np
import pytest

from magpies.image_shift import ShiftCalibration

# Mirrored, rotated and slightly skewed axes, as found between image shift and MM.
MATRIX = np.array([[-0.47, 0.91], [0.85, 0.43]])
OFFSET = np.array([1000.0, -2000.0])
SHIFTS = np.array([[0.5, 0.9], [-1.2, 0.1], [0.4, -0.4], [1.4, 0.3], [-0.4, -2.0]])


def positions(shift_um):
    return shift_um @ MATRIX.T * 1e4 + OFFSET


def test_calibration_predicts_a_position_it_has_not_seen():
    calibration = ShiftCalibration.fit(SHIFTS, positions(SHIFTS))

    new = np.array([[2.0, -0.6]])

    np.testing.assert_allclose(calibration.predict(new), positions(new), atol=1e-6)


def test_wrong_placement_stands_out_when_left_out_of_the_fit():
    placed = positions(SHIFTS)
    placed[2] += [300.0, -400.0]
    others = np.arange(len(SHIFTS)) != 2

    calibration = ShiftCalibration.fit(SHIFTS[others], placed[others])
    distance = np.linalg.norm(calibration.predict(SHIFTS) - placed, axis=1)

    np.testing.assert_allclose(distance, [0, 0, 500, 0, 0], atol=1e-6)


def test_fit_needs_three_positions_that_are_not_on_a_line():
    with pytest.raises(ValueError, match="three"):
        ShiftCalibration.fit(SHIFTS[:2], positions(SHIFTS[:2]))
    line = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    with pytest.raises(ValueError, match="line"):
        ShiftCalibration.fit(line, positions(line))
