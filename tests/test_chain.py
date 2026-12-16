import numpy as np
import pytest

from magpies.chain import Link, bound_90, chain, overlapping, with_in_plane
from magpies.geometry import Similarity

CENTRE = (1000.0, 2000.0, 300.0)


def link(transform=None, sd=(0.0, 0.0, 0.0), rotation_deg=(0.0, 0.0, 0.0), scale=0.0):
    return Link(
        transform or Similarity.identity(),
        np.array(CENTRE),
        np.diag(np.square(sd)),
        rotation_deg,
        scale,
    )


def test_position_is_mapped_through_both_links():
    first = Similarity.from_parameters(1.03, (1, -2, 3), (500, 600, 700))
    second = Similarity.from_parameters(0.98, (0, 1, -2), (-100, 50, 20))
    placed = chain(link(first), link(second))
    expected = second.apply(first.apply([CENTRE]))[0]
    np.testing.assert_allclose(placed.position, expected)
    np.testing.assert_allclose(placed.transform.apply([CENTRE])[0], expected)


def test_first_error_is_turned_and_scaled_by_the_second_link():
    turn = Similarity.from_parameters(2.0, (0, 0, 90))
    placed = chain(link(sd=(10, 0, 3)), link(turn))
    np.testing.assert_allclose(
        np.sqrt(np.diag(placed.covariance)), (0, 20, 6), atol=1e-9
    )


def test_independent_errors_add_in_quadrature():
    shift = Similarity.from_parameters(translation=(0, 0, 0))
    placed = chain(link(sd=(3, 3, 3)), link(shift, sd=(4, 4, 4)))
    np.testing.assert_allclose(np.sqrt(np.diag(placed.covariance)), (5, 5, 5))


def test_no_lever_arm_at_the_centre():
    second = link(sd=(1, 1, 1), rotation_deg=(1, 1, 1), scale=0.01)
    np.testing.assert_allclose(second.covariance_at(CENTRE), np.eye(3))


@pytest.mark.parametrize(
    "rotation_deg, scale, expected",
    [
        ((0, 0, 1), 0.0, (0, np.deg2rad(1) * 5000, 0)),  # turning moves sideways
        ((0, 1, 0), 0.0, (0, 0, np.deg2rad(1) * 5000)),  # tilting moves in depth
        ((1, 0, 0), 0.0, (0, 0, 0)),  # the point lies on the axis
        ((0, 0, 0), 0.01, (50, 0, 0)),  # scaling moves outwards
    ],
)
def test_lever_arm_along_x(rotation_deg, scale, expected):
    point = np.add(CENTRE, (5000, 0, 0))
    covariance = link(rotation_deg=rotation_deg, scale=scale).covariance_at(point)
    np.testing.assert_allclose(np.sqrt(np.diag(covariance)), expected, atol=1e-9)


def test_lever_arm_is_measured_in_the_fixed_volume():
    second = link(Similarity.from_parameters(2.0), scale=0.01)
    covariance = second.covariance_at(np.add(CENTRE, (0, 5000, 0)))
    assert np.sqrt(covariance[1, 1]) == pytest.approx(100)


def test_propagated_error_matches_simulated_links():
    rng = np.random.default_rng(1)
    first = Similarity.from_parameters(1.03, (1, 2, 5), (9000, -7000, 400))
    second = Similarity.from_parameters(0.98, (1, 0, -2), (100, 200, 300))
    sd1, sd2, turn_sd, scale_sd = (20, 10, 40), (30, 30, 80), (0.3, 0.2, 0.1), 0.002
    middle = np.array([1000.0, 1000.0, 500.0])
    placed = chain(
        Link(first, np.array(CENTRE), np.diag(np.square(sd1)), (0, 0, 0), 0.0),
        Link(second, middle, np.diag(np.square(sd2)), turn_sd, scale_sd),
    )
    points = first.apply([CENTRE]) + rng.normal(scale=sd1, size=(20000, 3))
    pivot = second.apply([middle])[0]
    samples = [
        Similarity.from_parameters(
            1 + rng.normal(scale=scale_sd),
            rng.normal(scale=turn_sd),
            rng.normal(scale=sd2),
            pivot,
        ).apply(second.apply([point]))[0]
        for point in points
    ]
    simulated = np.cov(np.transpose(samples))
    scale = np.sqrt(np.outer(np.diag(simulated), np.diag(simulated)))
    np.testing.assert_allclose(placed.covariance / scale, simulated / scale, atol=0.04)


def test_bound_holds_90_percent_of_normal_errors():
    errors = np.random.default_rng(0).normal(scale=(5, 10, 20), size=(100_000, 3))
    within = (np.abs(errors) < bound_90(np.diag([25, 100, 400]))).mean(0)
    np.testing.assert_allclose(within, 0.9, atol=0.005)


def test_contributions_show_which_link_dominates():
    placed = chain(link(sd=(1, 1, 50)), link(sd=(20, 20, 10)))
    assert placed.dominant == ("second", "second", "first")


def square(x, y, turn=0.0):
    corners = np.array([(-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0)])
    moved = Similarity.from_parameters(rotation_deg=(0, 0, turn), translation=(x, y, 0))
    return moved.apply(corners)


@pytest.mark.parametrize(
    "other, expected",
    [
        (square(90, 0), True),
        (square(110, 0), False),
        (square(0, 0), True),
        (square(110, 0, turn=45), True),  # its corner reaches in
        (square(95, 95, turn=45), False),  # only the bounding boxes overlap
    ],
)
def test_overlap_of_footprints(other, expected):
    assert overlapping(square(0, 0), other) is expected
    assert overlapping(other, square(0, 0)) is expected


def test_in_plane_spread_replaces_only_the_xy_error():
    stand_in = np.diag(np.square([49.0, 20.0, 34.0]))
    covariance = with_in_plane(stand_in, 10.0)
    errors = np.random.default_rng(0).multivariate_normal(
        np.zeros(3), covariance, 20000
    )
    sideways = np.linalg.norm(errors[:, :2], axis=1)
    assert np.percentile(sideways, 90) == pytest.approx(10.0, rel=0.03)
    assert covariance[2, 2] == 34.0**2
    np.testing.assert_array_equal(stand_in, np.diag(np.square([49.0, 20.0, 34.0])))


@pytest.mark.parametrize("spread", [None, np.inf, np.nan])
def test_without_a_finite_spread_the_stand_in_stays(spread):
    stand_in = np.diag(np.square([49.0, 20.0, 34.0]))
    np.testing.assert_array_equal(with_in_plane(stand_in, spread), stand_in)
