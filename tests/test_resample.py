import numpy as np
import torch

from magpies.geometry import Similarity
from magpies.resample import resample

VOXEL = (10.0, 10.0, 10.0)


def test_identity_returns_the_same_volume():
    volume = torch.rand(6, 7, 8)
    moved = resample(volume, VOXEL, volume.shape, VOXEL, Similarity.identity())
    torch.testing.assert_close(moved, volume, atol=1e-5, rtol=0)


def test_output_voxel_reads_the_source_at_the_transformed_position():
    z, y, x = torch.meshgrid(*(torch.arange(30.0),) * 3, indexing="ij")
    ramp = x + 100 * y + 10_000 * z  # each value names its own position
    transform = Similarity.from_parameters(
        scale=1.1, rotation_deg=(3, -5, 20), translation=(90.0, 60.0, 80.0)
    )
    out = resample(ramp, VOXEL, (4, 5, 6), (12.0, 11.0, 10.0), transform)
    x0, y0, z0 = transform.apply([[5 * 12.0, 4 * 11.0, 3 * 10.0]])[0] / 10.0
    np.testing.assert_allclose(out[3, 4, 5], x0 + 100 * y0 + 10_000 * z0, rtol=1e-4)


def test_positions_outside_the_source_are_zero():
    far = Similarity.from_parameters(translation=(1e5, 0, 0))
    assert (resample(torch.ones(5, 5, 5), VOXEL, (5, 5, 5), VOXEL, far) == 0).all()
