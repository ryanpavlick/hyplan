"""Climbing and descending legs in wind must add up, in distance and time."""

import datetime

import numpy as np
import pytest

from hyplan.aircraft import NASA_ER2, KingAirB200
from hyplan.dubins3d import DubinsPath2D
from hyplan.flight_line import FlightLine
from hyplan.planning import compute_flight_plan
from hyplan.planning.isochrone import _leg_time
from hyplan.units import ureg
from hyplan.waypoint import Waypoint
from hyplan.winds import ConstantWindField

T0 = datetime.datetime(2027, 1, 1, tzinfo=datetime.timezone.utc)
WIND_FROM = {"head": 90.0, "tail": 270.0, "cross": 0.0, "quarter": 45.0}


@pytest.fixture(scope="module", params=["er2", "b200"])
def case(request):
    """Aircraft, low and high altitude (ft), leg length (degrees of longitude)."""
    if request.param == "er2":
        return NASA_ER2(), 45_000, 60_000, 5.0
    return KingAirB200(), 5_000, 25_000, 4.0


def leg(low, high, lon, climbing):
    first, last = (low, high) if climbing else (high, low)
    return (Waypoint(0.0, 0.0, 90.0, first * ureg.feet),
            Waypoint(0.0, lon, 90.0, last * ureg.feet))


@pytest.mark.parametrize("climbing", [True, False])
@pytest.mark.parametrize("wind", WIND_FROM)
def test_matches_reachability_timing(case, wind, climbing):
    """The isochrone code times legs independently, in ground distance."""
    aircraft, low, high, lon = case
    start, end = leg(low, high, lon, climbing)
    field = ConstantWindField(58 * ureg.knot, WIND_FROM[wind])
    expected, _ = _leg_time(
        aircraft=aircraft, start_wp=start, end_wp=end,
        cruise_altitude=high * ureg.feet, t_anchor=T0, wind_source=field,
        wind_sampling="phase_midpoint")
    plan = compute_flight_plan(aircraft, [start, end], wind_source=field, takeoff_time=T0)
    assert plan.time_to_segment.sum() == pytest.approx(expected, abs=0.05)
    assert plan["distance"].sum() == pytest.approx(lon * 60.108, rel=1e-3)


@pytest.mark.parametrize("u", [-30.0, 30.0])
def test_cruise_covers_the_remaining_ground(u):
    start, end = leg(45_000, 60_000, 1.8, True)
    er2 = NASA_ER2()
    info = er2.time_to_cruise(start, end, wind=(u, 0.0))
    climb, cruise = info["phases"]["climb"], info["phases"]["cruise"]
    ground = info["dubins_path"].ground_length.m_as(ureg.nautical_mile)
    assert (climb["distance"] + cruise["distance"]).m_as(ureg.nautical_mile) == (
        pytest.approx(ground))
    speed = (cruise["distance"] / (cruise["end_time"] - cruise["start_time"])).m_as(ureg.knot)
    expected = er2.cruise_speed_at(60_000 * ureg.feet).m_as(ureg.knot) + u * 3600 / 1852
    assert speed == pytest.approx(expected, rel=2e-3)
    # The climb ends on the map where its distance says it does.
    assert climb["end_lon"] * 60.108 == pytest.approx(
        climb["distance"].m_as(ureg.nautical_mile), rel=2e-3)


def test_tailwind_does_not_force_a_spiral():
    """68 nmi of climb fits in a 75 nmi leg, though only 65 nmi is flown in air."""
    start, end = leg(45_000, 60_000, 1.25, True)
    info = NASA_ER2().time_to_cruise(start, end, wind=(30.0, 0.0))
    assert list(info["phases"]) == ["climb", "cruise"]


def test_ground_length():
    start, end = leg(45_000, 45_000, 2.0, True)
    still = DubinsPath2D(start, end, 200.0, 20.0)
    assert still.ground_length.magnitude == pytest.approx(still.length.magnitude)
    windy = DubinsPath2D(start, end, 200.0, 20.0, wind=(40.0, 0.0))
    assert windy.ground_length.magnitude == pytest.approx(still.length.magnitude, rel=1e-3)
    assert windy.length.magnitude < 0.9 * windy.ground_length.magnitude
    half = windy.ground_length.magnitude / 2
    assert windy.sample_at_distance(windy.air_distance_at(half))[1] == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("lon, speed, bank", [
    (1.0, 40.0, 30.0), (1.0, 70.0, 30.0), (30.0, 70.0, 30.0), (0.01, 70.0, 30.0)])
def test_ground_length_resolves_tight_turns(lon, speed, bank):
    """With almost no wind, ground and air distance agree, also for slow aircraft."""
    path = DubinsPath2D(
        Waypoint(0.0, 0.0, 90.0), Waypoint(0.0, lon, 270.0), speed, bank, wind=(0.01, 0.0))
    assert path.ground_length.magnitude == pytest.approx(path.length.magnitude, rel=5e-4)


@pytest.mark.parametrize("lon, wind", [
    (1.0, (15.0, 10.0)), (1.0, (-25.0, 0.0)), (0.01, (5.0, 5.0)), (0.01, (-20.0, 12.0))])
def test_ground_length_in_wind_matches_a_dense_sum(lon, wind):
    path = DubinsPath2D(
        Waypoint(0.0, 0.0, 90.0), Waypoint(0.0, lon, 270.0), 40.0, 30.0, wind=wind)
    xy = np.array([path._solver.get_coordinates_at(t)[:2]
                   for t in np.linspace(0.0, path._duration_s, 20_001)])
    dense = np.hypot(*np.diff(xy, axis=0).T)
    assert path.ground_length.magnitude == pytest.approx(dense.sum(), rel=5e-4)
    # Halfway in time is halfway in air distance.
    assert path.air_distance_at(dense[:10_000].sum()) == pytest.approx(
        path.length.magnitude / 2, rel=2e-3)


def cruise_climb(aircraft, low, high, nmi, speed=None):
    start = Waypoint(0.0, 0.0, 90.0, low * ureg.feet, speed=speed, segment_type="cruise_climb")
    end = Waypoint(0.0, nmi / 60.108, 90.0, high * ureg.feet)
    return compute_flight_plan(aircraft, [start, end])


@pytest.mark.parametrize("aircraft, low, high, nmi", [
    (KingAirB200(), 1_000, 25_000, 1.0), (KingAirB200(), 1_000, 25_000, 0.0),
    (KingAirB200(), 25_000, 1_000, 1.0), (NASA_ER2(), 40_000, 65_000, 10.0)])
def test_impossible_cruise_climb_warns(caplog, aircraft, low, high, nmi):
    plan = cruise_climb(aircraft, low, high, nmi)
    assert "Make the leg longer" in caplog.text
    solve = aircraft._climb if high > low else aircraft._descend
    needed = solve(low * ureg.feet, high * ureg.feet)[0].m_as(ureg.minute)
    assert plan.time_to_segment.sum() == pytest.approx(needed)


def test_slow_cruise_climb_keeps_cruise_speed(caplog):
    er2 = NASA_ER2()
    plan = cruise_climb(er2, 60_000, 60_280, 400.0)
    assert "Make the leg longer" not in caplog.text
    speed = er2.cruise_speed_at(60_140 * ureg.feet).m_as(ureg.knot)
    assert plan.time_to_segment.sum() == pytest.approx(400.0 / speed * 60.0, rel=2e-3)


def test_line_end_keeps_its_own_speed():
    """The end waypoint's speed is for the leg that leaves the line."""
    alt = 60_000 * ureg.feet
    fast = 200 * ureg.meter / ureg.second
    line = FlightLine(
        Waypoint(0.0, 0.0, 90.0, alt, speed=70 * ureg.meter / ureg.second),
        Waypoint(0.0, 0.5, 90.0, alt, speed=fast, segment_type="cruise_climb"))
    longer = line.offset_along(1000 * ureg.meter, 1000 * ureg.meter)
    assert longer.waypoint1.speed.m_as("meter/second") == pytest.approx(70)
    assert longer.waypoint2.speed.m_as("meter/second") == pytest.approx(200)
    plan = compute_flight_plan(
        NASA_ER2(), [line, Waypoint(0.0, 2.5, 90.0, 60_200 * ureg.feet)])
    leg = plan[plan.segment_type == "cruise_climb"].iloc[0]
    assert leg["distance"] / leg["time_to_segment"] * 60 == pytest.approx(
        fast.m_as(ureg.knot), rel=1e-3)


def test_a_lines_own_speed_is_used():
    alt = 60_000 * ureg.feet
    line = FlightLine(
        Waypoint(0.0, 0.0, 90.0, alt, speed=100 * ureg.meter / ureg.second),
        Waypoint(0.0, 2.0, 90.0, alt))
    plan = compute_flight_plan(NASA_ER2(), [line])
    flown = plan[plan.segment_type == "flight_line"].iloc[0]
    assert flown["distance"] * 1852 / flown["time_to_segment"] / 60 == pytest.approx(100, rel=1e-3)
