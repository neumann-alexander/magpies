import json
import runpy
import sys
from pathlib import Path
from types import ModuleType

import mrcfile
import numpy as np
import pytest
from scipy.ndimage import affine_transform

from magpies.geometry import Similarity
from magpies.similarity import organiser_scores


@pytest.fixture
def organisers(monkeypatch):
    """Stands in for their package: three images, compared by correlation."""
    module = ModuleType("hackathon_alignment.compare")

    def compare_structural_similarity_2d(image, target):
        return np.corrcoef(image.ravel(), target.ravel())[0, 1]

    def check_correlations_3d(low, pair):
        high, matrix = pair
        warped = affine_transform(low, matrix, output_shape=high.shape)
        scores = [
            module.compare_structural_similarity_2d(high[i], warped[i])
            for i in range(3)
        ]
        return sum(scores) / 3, 0.0

    module.compare_structural_similarity_2d = compare_structural_similarity_2d
    module.check_correlations_3d = check_correlations_3d
    monkeypatch.setitem(sys.modules, "hackathon_alignment", ModuleType("h"))
    monkeypatch.setitem(sys.modules, "hackathon_alignment.compare", module)
    return module


def test_scores_come_with_the_single_images_and_leave_their_code_alone(organisers):
    fixed = np.random.default_rng(0).normal(size=(60, 90, 100)).astype(np.float32)
    moving = fixed[30:36, 40:60, 50:72]
    right = Similarity.from_parameters(translation=(500.0, 400.0, 300.0))
    wrong = Similarity.from_parameters(translation=(540.0, 400.0, 300.0))
    original = organisers.compare_structural_similarity_2d
    voxel = [10.0] * 3
    mean, images = organiser_scores(moving, voxel, fixed, voxel, right)
    assert len(images) == 3
    assert mean == pytest.approx(np.mean(images)) == pytest.approx(1)
    assert organiser_scores(moving, voxel, fixed, voxel, wrong)[0] < 0.3
    assert organisers.compare_structural_similarity_2d is original


def test_the_script_adds_scores_that_the_report_lists(organisers, tmp_path):
    fixed = np.random.default_rng(0).normal(size=(60, 90, 100)).astype(np.float32)
    paths = tmp_path / "hm_1.mrc", tmp_path / "mm.mrc"
    for path, data in zip(paths, (fixed[30:36, 40:60, 50:72], fixed), strict=True):
        with mrcfile.new(path) as mrc:
            mrc.set_data(data)
            mrc.voxel_size = 10.0
    placement = Similarity.from_parameters(translation=(500.0, 400.0, 300.0))
    record = {"hm": str(paths[0]), "transform": placement.matrix.tolist()}
    run = {"mm": str(paths[1]), "results": [record]}
    (tmp_path / "in.json").write_text(json.dumps(run))
    script = Path(__file__).parent.parent / "scripts" / "score_with_organisers.py"
    score = runpy.run_path(str(script))["main"]
    score([str(tmp_path / "in.json"), "--out", str(tmp_path / "out.json")])
    (scored,) = json.loads((tmp_path / "out.json").read_text())["results"]
    assert scored["ssim"]["This placement"] == pytest.approx(1)
    assert scored["ssim"]["Mirrored"] < 0.3
    assert len(scored["ssim_images"]["Mirrored"]) == 3
