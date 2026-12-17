import json

import numpy as np
import pytest
from scipy.ndimage import affine_transform, center_of_mass

from magpies import cli
from magpies.export import to_organiser_transform
from magpies.geometry import Similarity


def test_matrix_takes_high_mag_voxel_indices_to_low_mag_ones_in_zyx():
    placement = Similarity.from_parameters(translation=(400.0, 800.0, 1200.0))
    matrix = to_organiser_transform(placement, [10.0] * 3, [40.0] * 3)
    # High-mag voxel z=4, y=8, x=12 lies at (120, 80, 40) Å, so at (520, 880, 1240).
    np.testing.assert_allclose(matrix @ [4, 8, 12, 1], [31, 22, 13, 1])


def test_rotation_scale_and_unequal_voxels_agree_with_our_transform():
    placement = Similarity.from_parameters(
        translation=(300.0, -50.0, 70.0), rotation_deg=(2.0, -3.0, 30.0), scale=1.02
    )
    high, low = np.array([10.0, 11.0, 12.0]), np.array([40.0, 41.0, 42.0])
    index = np.array([5.0, 6.0, 7.0])  # x, y, z
    expected = placement.apply([index * high])[0] / low
    matrix = to_organiser_transform(placement, high, low)
    np.testing.assert_allclose((matrix @ [*index[::-1], 1])[:3], expected[::-1])


def test_affine_transform_cuts_the_right_place_out_of_low_mag():
    low = np.random.default_rng(0).normal(size=(12, 14, 16))
    placement = Similarity.from_parameters(translation=(120.0, 80.0, 40.0))
    matrix = to_organiser_transform(placement, [40.0] * 3, [40.0] * 3)
    cut = affine_transform(low, matrix, output_shape=(4, 5, 6), order=1)
    assert cut == pytest.approx(low[1:5, 2:7, 3:9])


PLACEMENT = Similarity.from_parameters(
    scale=1.03, rotation_deg=(1.0, -2.0, 20.0), translation=(900.0, 500.0, 300.0)
)


@pytest.fixture
def results(tmp_path):
    """HM with unequal sides placed in LM, as magpies chain writes it."""
    path = tmp_path / "hm_in_lm.json"
    record = {
        "hm": "data/hm_1.mrc",
        "shape": [20, 30, 40],
        "voxel_size": [20.0] * 3,
        "transform": PLACEMENT.matrix.tolist(),
        "reliable": True,
    }
    run = {
        "moving": "HM",
        "fixed": "LM",
        "lm": "data/lm.mrc",
        "lm_voxel_size": [50.0] * 3,
        "results": [record],
    }
    path.write_text(json.dumps(run))
    return path


@pytest.mark.parametrize("name", ["organiser", "rfi"])
def test_exported_matrix_puts_high_mag_at_the_known_place_and_back(
    results, tmp_path, name
):
    out = tmp_path / "out"
    cli.main(["export", "--results", str(results), "--format", name, "--out", str(out)])
    matrix = np.loadtxt(out / "hm_1_in_LM.txt")

    blob = np.array([12.0, 9.0, 27.0])  # z, y, x in HM voxels
    z, y, x = np.indices((20, 30, 40))
    squared = (z - blob[0]) ** 2 + (y - blob[1]) ** 2 + (x - blob[2]) ** 2
    hm = np.exp(-squared / (2 * 3.0**2))
    # Worked out with our own transform, in Å and x, y, z.
    expected = PLACEMENT.apply([blob[::-1] * 20.0])[0][::-1] / 50.0

    in_lm = affine_transform(hm, np.linalg.inv(matrix), output_shape=(20, 30, 40))
    assert center_of_mass(in_lm) == pytest.approx(expected, abs=0.1)
    back = affine_transform(in_lm, matrix, output_shape=hm.shape)
    assert np.corrcoef(back.ravel(), hm.ravel())[0, 1] > 0.99


def test_json_keeps_our_matrix_and_says_what_it_means(results, tmp_path):
    cli.main(["export", "--results", str(results), "--out", str(tmp_path / "out")])
    content = json.loads((tmp_path / "out" / "hm_1_in_LM.json").read_text("utf-8"))
    np.testing.assert_array_equal(content["matrix"], PLACEMENT.matrix)
    assert "Å" in content["convention"]
    assert content["moving_voxel_size"] == [20.0] * 3
    assert content["fixed_voxel_size"] == [50.0] * 3


def test_unreliable_placements_are_named(results, tmp_path, capsys):
    run = json.loads(results.read_text())
    run["results"][0]["reliable"] = False
    results.write_text(json.dumps(run))
    out = tmp_path / "out"
    cli.main(
        ["export", "--results", str(results), "--format", "rfi", "--out", str(out)]
    )
    assert "not reliable: hm_1.mrc" in capsys.readouterr().err
    assert "reliable: no" in (out / "hm_1_in_LM.txt").read_text()


def test_placements_never_overwrite_each_other(results, tmp_path, capsys):
    twice = ["export", "--results", str(results), str(results)]
    with pytest.raises(SystemExit):
        cli.main([*twice, "--out", str(tmp_path / "out")])
    assert "both be written" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
