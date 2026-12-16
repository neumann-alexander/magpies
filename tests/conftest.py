from types import SimpleNamespace

import pytest
import torch

from magpies.geometry import Similarity
from magpies.preprocess import bandpass
from magpies.resample import resample

VOXEL = (40.0, 40.0, 40.0)


def structure(shape, seed=0):
    """Smooth random texture, sharp enough to pin down a position."""
    field = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    field = bandpass(field, VOXEL, longest=1600, shortest=160)
    return field / field.std()


@pytest.fixture(scope="session")
def pair():
    """A small HM volume cut from a larger MM volume by a known transform."""
    mm = structure((48, 128, 128))
    hm_shape = (32, 52, 52)
    centre = tuple((n - 1) / 2 * 40.0 for n in reversed(hm_shape))
    target = (2700.0, 2300.0, 1000.0)
    truth = Similarity.from_parameters(
        scale=1.015,
        rotation_deg=(2.0, -1.5, 4.0),
        centre=centre,
        translation=[t - c for t, c in zip(target, centre, strict=True)],
    )
    hm = resample(mm, VOXEL, hm_shape, VOXEL, truth)
    noise = torch.randn(hm_shape, generator=torch.Generator().manual_seed(5))
    return SimpleNamespace(
        mm=mm, hm=hm + 0.3 * noise, voxel=VOXEL, truth=truth, centre=centre
    )
