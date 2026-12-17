import json

import mrcfile
import numpy as np
import pytest

from magpies.chain import RADIUS_90, Z_90
from magpies.geometry import Similarity
from magpies.records import (
    chain_records,
    pair,
    placements,
    scene_from_records,
    summary,
)
from magpies.scene import Result, Scene


def record(path, shift, voxel, in_plane=10.0, depth=20.0, failed=()):
    return {
        "hm": path,
        "shape": [5, 11, 21],
        "voxel_size": [voxel] * 3,
        "transform": Similarity.from_parameters(translation=shift).matrix.tolist(),
        "centre_mm_voxels": [1.0, 2.0, 3.0],
        "scale": 1.0,
        "spread": {"in_plane": in_plane, "depth": depth},
        "reliable": not failed,
        "failed_checks": list(failed),
    }


def run(levels, fixed, voxel, *records):
    moving, target = levels
    return {
        "moving": moving,
        "fixed": target,
        "mm": fixed,
        "mm_voxel_size": [voxel] * 3,
        "results": list(records),
    }


@pytest.fixture
def links():
    return (
        run(("HM", "MM"), "mm.mrc", 40.0, record("hm_1.mrc", (500, 600, 700), 10.0)),
        run(("MM", "LM"), "lm.mrc", 100.0, record("mm.mrc", (50, 60, 70), 40.0)),
    )


def test_chain_adds_positions_and_combines_the_errors_of_both_links(links):
    (placed,) = chain_records(*links)["results"]
    # The middle of HM is at (100, 50, 20) Å.
    assert placed["centre_angstrom"] == pytest.approx([650, 710, 790])
    assert placed["centre_lm_voxels"] == pytest.approx([6.5, 7.1, 7.9])
    sideways = Z_90 * np.sqrt(2) * 10 / RADIUS_90
    expected = [sideways, sideways, np.sqrt(2) * 20]
    assert placed["bound90_angstrom"] == pytest.approx(expected)
    assert placed["reliable"] is True


def test_chain_takes_measured_errors_but_keeps_the_xy_error_of_each_volume(links):
    errors = {
        "HM in MM": {"covariance": np.diag([900.0, 900.0, 1600.0]).tolist()},
        "MM in LM": {
            "covariance": np.diag([0.0, 0.0, 900.0]).tolist(),
            "rotation_sd_deg": [0, 0, 0],
            "scale_sd": 0.0,
        },
    }
    (placed,) = chain_records(*links, errors)["results"]
    sideways = Z_90 * 10 / RADIUS_90
    expected = [sideways, sideways, Z_90 * 50]
    assert placed["bound90_angstrom"] == pytest.approx(expected)


@pytest.mark.parametrize("link", [0, 1])
def test_chain_without_an_error_estimate_gives_no_bound(links, link):
    links[link]["results"][0]["spread"] = {"in_plane": None, "depth": 3.0}
    (placed,) = chain_records(*links)["results"]
    assert placed["bound90_angstrom"] is None
    json.dumps(placed, allow_nan=False)


def test_chain_is_only_reliable_if_both_links_are(links):
    weak = links[1]["results"][0]
    weak["reliable"], weak["failed_checks"] = False, ["depth_rival"]
    (placed,) = chain_records(*links)["results"]
    assert placed["reliable"] is False
    assert placed["failed_checks"] == ["MM in LM: depth_rival"]


def test_chain_needs_exactly_one_placement_of_mm(links):
    links[1]["results"] *= 2
    with pytest.raises(ValueError, match="exactly one"):
        chain_records(*links)


def test_chain_reads_the_geometry_from_the_volumes_if_the_record_has_none(
    links, tmp_path
):
    path = tmp_path / "hm.mrc"
    with mrcfile.new(path) as mrc:
        mrc.set_data(np.zeros((5, 11, 21), np.float32))
        mrc.voxel_size = 10.0
    old = links[0]["results"][0]
    del old["shape"], old["voxel_size"]
    old["hm"] = str(path)
    (placed,) = chain_records(*links)["results"]
    assert placed["centre_angstrom"] == pytest.approx([650, 710, 790])


def test_summary_shows_errors_and_failed_checks_of_every_pair(links):
    hm_in_mm, mm_in_lm = links
    hm_in_mm["results"].append(
        record("hm_2.mrc", (0, 0, 0), 10.0, failed=["runner_up", "score"])
    )
    chained = chain_records(hm_in_mm, mm_in_lm)
    table, legend, *_ = summary([hm_in_mm, mm_in_lm, chained]).split("\n\n")
    assert "90 %" in legend
    lines = table.splitlines()
    assert len({len(line) for line in lines}) == 1
    assert len(lines) == 2 + 2 + 1 + 2
    assert "hm_1" in lines[2] and "HM in MM" in lines[2] and "yes" in lines[2]
    assert "NO" in lines[3] and "runner_up, score" in lines[3]
    assert "MM in LM" in lines[4]
    assert "HM in LM" in lines[5]


def test_older_records_take_the_pair_from_the_folder_names(links):
    old = links[0]
    del old["moving"], old["fixed"]
    assert pair(old) == "? in ?"
    old["mm"] = "data/MediumMag/high/ts_014.mrc"
    old["results"][0]["hm"] = "data/HighMag/ts_001.mrc"
    assert pair(old) == "HM in MM"


@pytest.mark.parametrize(
    ("voxel", "expected"),
    [
        (40.0, ["runner_up", "depth_uncertainty"]),
        (140.0, ["runner_up"]),  # the limit for the depth grows with the voxel size
        (None, ["not recorded"]),
    ],
)
def test_older_records_repeat_the_checks_from_the_scores(links, voxel, expected):
    run, weak = links[0], links[0]["results"][0]
    run["mm_voxel_size"] = voxel and [voxel] * 3
    del weak["failed_checks"]
    weak |= {
        "reliable": False,
        "runner_up": 0.9,
        "score": 0.3,
        "depth_rival": 0.1,
        "projection_score": 0.5,
        "depth_uncertainty": 200.0,
        "halves_agreement": 1.0,
    }
    assert placements(run)[0].failed_checks == expected


def test_summary_copes_with_missing_estimates(links):
    links[0]["results"][0]["spread"] = {"in_plane": None, "depth": None}
    del links[0]["results"][0]["failed_checks"]
    links[0]["results"][0]["reliable"] = False
    assert "NO" in summary([links[0]])


def test_scene_holds_every_volume_and_the_transforms_to_the_reference(tmp_path):
    paths = {}
    for name, voxel in (("hm_1", 10.0), ("mm", 40.0), ("lm", 100.0)):
        paths[name] = tmp_path / f"{name}.mrc"
        with mrcfile.new(paths[name]) as mrc:
            mrc.set_data(np.zeros((5, 11, 21), np.float32))
            mrc.voxel_size = voxel
    runs = [
        run(
            ("HM", "MM"),
            str(paths["mm"]),
            40.0,
            record(str(paths["hm_1"]), (500, 600, 700), 10.0, failed=["score"]),
        ),
        run(
            ("MM", "LM"),
            str(paths["lm"]),
            100.0,
            record(str(paths["mm"]), (50, 60, 70), 40.0),
        ),
    ]
    folder = tmp_path / "view"
    files = scene_from_records(runs, folder)
    assert files == scene_from_records(runs, folder)  # converted volumes are kept
    scene, result = Scene.load(files[0]), Result.load(files[1])
    assert scene.reference == "LM"
    assert {n: v.level for n, v in scene.volumes.items()} == {
        "hm_1": "HM",
        "MM": "MM",
        "LM": "LM",
    }
    assert all(p.exists() for v in scene.volumes.values() for p in v.images.values())
    moved = result.to_reference("hm_1", "LM").apply([(0, 0, 0)])[0]
    assert moved == pytest.approx([550, 660, 770])
    assert "hm_1" in result.name  # named as unreliable


def test_scene_needs_to_know_the_magnifications(links, tmp_path):
    del links[0]["moving"]
    with pytest.raises(ValueError, match="moving"):
        scene_from_records([links[0]], tmp_path)


def test_summary_gives_the_advice_once_for_all_volumes_with_the_same_flag(links):
    run = links[0]
    run["results"].append(record("hm_2.mrc", (0, 0, 0), 10.0))
    text = summary([run])
    assert "hm_1, hm_2: only 5 nm thick" in text
    assert text.count("What to do:") == 1
    assert "flags" in text.splitlines()[0] and "thin" in text.splitlines()[2]


def test_recorded_flags_are_shown_as_they_are(links):
    flag = {"id": "edge", "message": "ends here", "advice": "Go on."}
    links[0]["results"][0]["flags"] = [flag]
    assert placements(links[0])[0].flags == [flag]


def test_chain_takes_over_the_flags_of_both_links_and_names_them(links):
    (placed,) = chain_records(*links)["results"]
    assert [f["message"] for f in placed["flags"]] == [
        "HM in MM: only 5 nm thick",
        "MM in LM: only 20 nm thick",
    ]


def test_chain_is_compared_with_direct_placements(links):
    direct = run(
        ("HM", "LM"), "lm.mrc", 100.0, record("a/hm_1.mrc", (550, 660, 770), 10.0)
    )
    direct["results"][0]["depth_uncertainty"] = 20.0
    (placed,) = chain_records(*links, direct=direct)["results"]
    assert "closure" not in [f["id"] for f in placed["flags"]]
    direct["results"][0]["transform"][2][3] += 900
    chained = chain_records(*links, direct=direct)
    (placed,) = chained["results"]
    assert "closure" in [f["id"] for f in placed["flags"]]
    assert "closure" in summary([chained])
