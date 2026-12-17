import numpy as np
import pytest

from magpies.flags import closure_flags, group_flags, placement_flags
from magpies.geometry import Similarity


def record(centre, thickness=2560.0, checks=(), **more):
    """A volume of 6000 x 6000 Å whose middle sits at centre (Å)."""
    shape = [round(thickness / 40) + 1, 151, 151]
    middle = (np.array(shape[::-1]) - 1) / 2 * 40
    shift = np.array(centre) - middle
    return {
        "hm": "hm_1.mrc",
        "shape": shape,
        "voxel_size": [40.0] * 3,
        "transform": Similarity.from_parameters(translation=shift).matrix.tolist(),
        "spread": {"in_plane": 5.0, "depth": 10.0},
        "reliable": not checks,
        "failed_checks": list(checks),
        **more,
    }


def run(**more):
    """MM of 40000 x 40000 x 12000 Å."""
    return {
        "mm": "mm.mrc",
        "mm_voxel_size": [40.0] * 3,
        "mm_shape": [301, 1001, 1001],
        "results": [],
        **more,
    }


def ids(flags):
    return [f["id"] for f in flags]


def test_a_good_placement_has_no_flags():
    assert placement_flags(run(), record((20000, 20000, 6000))) == []


@pytest.mark.parametrize(
    ("centre", "side"),
    [
        ((20000, 20000, 1000), "bottom"),
        ((20000, 20000, 11500), "top"),
        ((1000, 20000, 6000), "side"),
        ((20000, 39500, 6000), "side"),
    ],
)
def test_a_volume_past_the_edge_is_flagged(centre, side):
    (flag,) = placement_flags(run(), record(centre))
    assert flag["id"] == "edge"
    assert side in flag["message"]
    assert "past" in flag["message"]
    assert flag["advice"]


def test_close_to_the_edge_counts_too():
    (flag,) = placement_flags(run(), record((20000, 20000, 1380)))
    assert flag["id"] == "edge"
    assert "only 10 nm" in flag["message"]


def test_depth_edge_advises_a_deeper_box():
    (flag,) = placement_flags(run(), record((20000, 20000, 1000)))
    assert "deeper box" in flag["advice"]


def test_edge_of_the_searched_slices_advises_to_search_more():
    (flag,) = placement_flags(run(slices=[100, 300]), record((20000, 20000, 4200)))
    assert flag["id"] == "edge"
    assert "--slices" in flag["advice"]


def test_edge_is_skipped_if_the_size_of_the_larger_volume_is_unknown():
    unknown = run()
    del unknown["mm_shape"]
    assert placement_flags(unknown, record((20000, 20000, 1000))) == []


def test_thin_volume_is_flagged_even_if_all_checks_passed():
    (flag,) = placement_flags(run(), record((20000, 20000, 6000), thickness=760))
    assert flag["id"] == "thin"
    assert "thicker" in flag["advice"]


@pytest.mark.parametrize(
    "check", ["depth_rival", "depth_uncertainty", "halves_agreement"]
)
def test_uncertain_depth_is_flagged(check):
    flagged = record((20000, 20000, 6000), checks=[check])
    assert ids(placement_flags(run(), flagged)) == ["depth"]


def test_other_failed_checks_are_no_depth_problem():
    flagged = record((20000, 20000, 6000), checks=["runner_up"])
    assert placement_flags(run(), flagged) == []


def chained(shifts, bound=(50.0, 50.0, 200.0)):
    return [
        {
            "hm": f"hm_{i}.mrc",
            "centre_angstrom": [1000.0 * i, 0.0, 5000.0],
            "bound90_angstrom": list(bound),
        }
        for i in range(len(shifts))
    ]


def direct(shifts, depth=100.0, reliable=True):
    found = []
    for i, shift in enumerate(shifts):
        r = record(np.array([1000.0 * i, 0.0, 5000.0]) + shift)
        found.append(
            r | {"hm": f"hm_{i}.mrc", "depth_uncertainty": depth, "reliable": reliable}
        )
    return found


def test_closure_within_the_bounds_is_not_flagged():
    shifts = [(10, -10, 100), (-20, 5, -150), (0, 0, 50)]
    single, common = closure_flags(chained(shifts), direct(shifts), 140.0)
    assert single == [[], [], []]
    assert common == []


def test_closure_outside_the_combined_bound_is_flagged_for_that_volume():
    shifts = [(0, 0, 0), (0, 0, 600), (0, 0, -50)]
    single, common = closure_flags(chained(shifts), direct(shifts), 140.0)
    assert [ids(f) for f in single] == [[], ["closure"], []]
    assert "60 nm" in single[1][0]["message"]
    assert "in depth" in single[1][0]["message"]
    assert common == []


def test_a_shift_that_all_volumes_share_points_to_the_tilt_axis():
    shifts = [(0, 0, 900), (0, 0, 1500), (0, 0, 1800), (0, 0, 1300)]
    _, common = closure_flags(chained(shifts), direct(shifts), 140.0)
    assert ids(common) == ["closure"]
    assert "tilt axis" in common[0]["advice"]
    assert "140 nm" in common[0]["message"]


def test_direct_match_elsewhere_is_no_evidence_unless_it_is_reliable():
    shifts = [(9000, 0, 0)]
    (single,), _ = closure_flags(chained(shifts), direct(shifts, reliable=False), 140.0)
    assert single == []
    (single,), _ = closure_flags(chained(shifts), direct(shifts), 140.0)
    assert ids(single) == ["closure"]


def test_unlimited_direct_depth_error_cannot_disagree_in_depth():
    shifts = [(0, 0, 900)]
    (single,), _ = closure_flags(chained(shifts), direct(shifts, depth=None), 140.0)
    assert single == []


def test_groups_list_the_volumes_and_give_each_advice_once():
    flag = {"id": "thin", "message": "75 nm thick", "advice": "Rebuild it."}
    text = group_flags([("a", [flag]), ("b", [flag]), ("c", [])])
    assert text == [("thin", "Rebuild it.", [("75 nm thick", ["a", "b"])])]


def test_parts_that_agree_are_not_flagged():
    parts = [[10, 0, 100], [0, 10, 60], [-10, 0, 140], [0, 0, 100]]
    good = record((20000, 20000, 6000), part_shifts=parts)
    assert placement_flags(run(), good) == []


@pytest.mark.parametrize(
    ("last", "words"), [((90, 0, 0), "9 nm sideways"), ((0, 0, 300), "30 nm in depth")]
)
def test_a_part_that_disagrees_is_flagged_as_distortion(last, words):
    parts = [[0, 0, 0], [0, 0, 0], [0, 0, 0], list(last)]
    bad = record((20000, 20000, 6000), part_shifts=parts)
    (flag,) = placement_flags(run(), bad)
    assert flag["id"] == "distortion"
    assert words in flag["message"]
    assert "alignment" in flag["advice"]


def test_too_few_clear_parts_say_nothing_about_distortion():
    bad = record((20000, 20000, 6000), part_shifts=[[0, 0, 0], [900, 0, 0]])
    assert placement_flags(run(), bad) == []


def test_closure_needs_volumes_with_the_same_names():
    other = direct([(0, 0, 0)])
    other[0]["hm"] = "rebuilt.mrc"
    with pytest.raises(ValueError, match="file name"):
        closure_flags(chained([(0, 0, 0)]), other, 140.0)


def test_it_is_said_if_most_direct_matches_are_useless():
    shifts = [(9000, 0, 0), (0, 9000, 0), (0, 0, 10)]
    _, common = closure_flags(chained(shifts), direct(shifts, reliable=False), 140.0)
    assert ids(common) == ["closure"]
    assert "could not be checked" in common[0]["message"]
    assert "1 of 3" in common[0]["message"]


def test_older_direct_results_without_spread_are_still_compared():
    other = direct([(0, 0, 900)], reliable=False)
    del other[0]["spread"]
    (single,), _ = closure_flags(chained([(0, 0, 900)]), other, 140.0)
    assert ids(single) == ["closure"]
    assert "not reliable itself" in single[0]["message"]
