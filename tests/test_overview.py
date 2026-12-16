import numpy as np

from magpies.geometry import Similarity
from magpies.overview import draw_overview
from magpies.pyramid import write_pyramid
from magpies.reslice import outline
from magpies.scene import Result, Scene, SceneVolume


def test_outline_is_the_mid_depth_footprint():
    corners = outline((11, 21, 31), (10.0, 10.0, 10.0), Similarity.identity())
    np.testing.assert_allclose(
        corners, [(0, 0, 50), (300, 0, 50), (300, 200, 50), (0, 200, 50)]
    )


def test_outline_follows_the_transform():
    transform = Similarity.from_parameters(2.0, (0.0, 0.0, 90.0), (1000.0, 0.0, 0.0))
    corners = outline((1, 21, 31), (10.0, 10.0, 10.0), transform)
    np.testing.assert_allclose(corners[1], (1000, 600, 0), atol=1e-9)


def test_overview_is_written_and_names_what_is_missing(tmp_path):
    data = np.random.default_rng(0).normal(size=(4, 40, 40)).astype(np.float32)
    for name in ("mm", "hm"):
        write_pyramid(data, (10.0, 10.0, 10.0), tmp_path / f"{name}.zarr")
    volumes = {
        "MM": SceneVolume("MM", {"WARP": tmp_path / "mm.zarr"}),
        "HM_01": SceneVolume("HM", {"WARP": tmp_path / "hm.zarr"}),
        "HM_02": SceneVolume("HM", {"WARP": tmp_path / "hm.zarr"}),
    }
    result = Result("r", {("HM_01", "MM"): Similarity.identity()})
    missing = draw_overview(Scene("MM", volumes), result, tmp_path / "o.png")
    assert missing == ["HM_02"]
    assert (tmp_path / "o.png").stat().st_size > 0
