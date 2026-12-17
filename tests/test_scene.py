import json

import numpy as np
import pytest

from magpies.geometry import Similarity
from magpies.scene import Result, Scene


@pytest.fixture
def scene_file(tmp_path):
    path = tmp_path / "scene.json"
    path.write_text(
        json.dumps(
            {
                "reference": "LM",
                "volumes": {
                    "LM": {"level": "LM", "images": {"WARP": "lm.zarr"}},
                    "MM": {"level": "MM", "images": {"WARP": "mm.zarr"}},
                    "HM_01": {"level": "HM", "images": {"IsoNet": "/abs/hm.zarr"}},
                },
            }
        )
    )
    return path


def test_image_paths_are_relative_to_the_scene_file(scene_file):
    scene = Scene.load(scene_file)
    assert scene.volumes["MM"].images["WARP"] == scene_file.parent / "mm.zarr"
    assert str(scene.volumes["HM_01"].images["IsoNet"]) == "/abs/hm.zarr"


def test_reconstructions_lists_each_kind_once(scene_file):
    assert Scene.load(scene_file).reconstructions == ["IsoNet", "WARP"]


def test_result_round_trip(tmp_path):
    transform = Similarity.from_parameters(1.01, (1.0, 2.0, 3.0), (10.0, 20.0, 30.0))
    Result("baseline", {("HM_01", "MM"): transform}).save(tmp_path / "r.json")
    loaded = Result.load(tmp_path / "r.json")
    assert loaded.name == "baseline"
    np.testing.assert_allclose(
        loaded.transforms["HM_01", "MM"].matrix, transform.matrix
    )


def test_transforms_chain_up_to_the_reference():
    to_mm = Similarity.from_parameters(1.01, (0.0, 0.0, 30.0), (100.0, 0.0, 0.0))
    to_lm = Similarity.from_parameters(0.99, (0.0, 2.0, 0.0), (0.0, 500.0, 0.0))
    result = Result("r", {("HM_01", "MM"): to_mm, ("MM", "LM"): to_lm})
    point = np.array([[10.0, 20.0, 30.0]])
    np.testing.assert_allclose(
        result.to_reference("HM_01", "LM").apply(point),
        to_lm.apply(to_mm.apply(point)),
    )


def test_reference_maps_to_itself():
    matrix = Result("r", {}).to_reference("MM", "MM").matrix
    np.testing.assert_array_equal(matrix, np.eye(4))


def test_volume_without_a_transform_is_reported():
    assert Result("r", {}).to_reference("HM_01", "MM") is None


def test_partner_is_the_volume_registered_to_or_the_reference():
    same = Similarity.identity()
    result = Result("r", {("HM_01", "MM"): same, ("MM", "LM"): same})
    assert result.partner("HM_01") == "MM"
    assert result.partner("HM_01", reference="LM") == "LM"
    assert result.partner("MM", reference="LM") == "LM"
    assert result.partner("LM", reference="LM") is None
    assert result.partner("HM_02") is None
    assert result.partner("HM_02", reference="LM") is None


def test_volume_gives_the_wanted_reconstruction_or_the_one_it_has(scene_file):
    volume = Scene.load(scene_file).volumes["MM"]
    assert volume.available("WARP") == "WARP"
    assert volume.available("IsoNet") == "WARP"
