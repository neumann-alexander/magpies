import numpy as np
import pytest
import torch

from magpies.geometry import Similarity
from magpies.mosaic import add_tile, fading_window
from magpies.resample import resample

VOXEL = (40.0, 40.0, 40.0)


def test_window_is_one_inside_and_fades_out_towards_every_face():
    window = fading_window((20, 40, 40), ramp=5)
    assert window[10, 20, 20] == 1
    assert window[5:15, 5:35, 5:35].min() == 1
    assert window[0].max() < 0.1
    assert window[:, :, -1].max() < 0.1


def test_tile_shows_the_volume_at_the_returned_place(pair):
    canvas = torch.zeros(60, 150, 160)
    movement = Similarity.from_parameters(
        scale=1.03, rotation_deg=(2, -1, 4), translation=(90, -50, 30)
    )
    placed = add_tile(
        canvas, pair.mm, VOXEL, movement, corner=(5, 20, 30), shape=(48, 120, 120)
    )
    # Reading the canvas through the returned transform gives the volume back.
    back = resample(canvas, VOXEL, pair.mm.shape, VOXEL, placed)
    inner = (slice(16, 32), slice(40, 88), slice(40, 88))
    both = torch.stack([back[inner].ravel(), pair.mm[inner].ravel()])
    assert torch.corrcoef(both)[0, 1] > 0.97
    assert placed.scale == pytest.approx(1.03)


def test_tile_is_centred_in_its_box_before_the_movement(pair):
    canvas = torch.zeros(60, 150, 160)
    placed = add_tile(
        canvas,
        pair.mm,
        VOXEL,
        Similarity.identity(),
        corner=(5, 20, 30),
        shape=(48, 120, 120),
    )
    centre = (np.array(pair.mm.shape[::-1]) - 1) / 2 * 40.0
    expected = (np.array([30, 20, 5]) + (np.array([120, 120, 48]) - 1) / 2) * 40.0
    assert placed.apply([centre])[0] == pytest.approx(expected)


def test_tile_leaves_the_rest_of_the_canvas_alone(pair):
    canvas = torch.zeros(60, 150, 160)
    add_tile(
        canvas,
        pair.mm,
        VOXEL,
        Similarity.identity(),
        corner=(5, 20, 30),
        shape=(48, 120, 120),
    )
    assert canvas[:, :20].abs().max() == 0
    assert canvas[:, :, 150:].abs().max() == 0
    assert canvas[:5].abs().max() == 0
