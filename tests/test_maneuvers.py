"""Tests for FlightBuilder and cruise-climb legs."""

import math
from itertools import pairwise
from types import SimpleNamespace

import pytest
from pyproj import Geod

from hyplan.aircraft import NASA_ER2, NASA_WB57, KingAirB200, load_aircraft_profile
from hyplan.aircraft._profile_io import (
    _aircraft_to_profile_dict,
    _profile_dict_to_kwargs,
)
from hyplan.exceptions import HyPlanValueError
from hyplan.flight_line import FlightLine
from hyplan.flight_patterns import racetrack, spiral
from hyplan.maneuvers import FlightBuilder, _rhumb_points
from hyplan.planning import compute_flight_plan
from hyplan.units import ureg
from hyplan.waypoint import Waypoint
from hyplan.winds import ConstantWindField

GEOD = Geod(ellps="WGS84")
FT, KM, MIN = ureg.feet, ureg.km, ureg.minute
WEST_WIND = {"wind_speed": 60 * ureg.knot, "wind_direction": 270.0}


@pytest.fixture(scope="module")
def er2():
    return NASA_ER2()


@pytest.fixture
def airport():
    return SimpleNamespace(
        latitude=34.9, longitude=-117.9, elevation=2300 * FT, icao_code="KEDW", name="Edwards")


def airborne(aircraft, heading=90.0, altitude=60_000, **wind):
    return FlightBuilder(
        aircraft, Waypoint(30.0, -130.0, heading, altitude * FT, name="start"), **wind)


def distance_km(a, b):
    return GEOD.inv(a.longitude, a.latitude, b.longitude, b.latitude)[2] / 1000


def assert_continuous(plan):
    """Each row starts where the last ended, in position and altitude."""
    for (_, a), (_, b) in zip(plan[:-1].iterrows(), plan[1:].iterrows(), strict=True):
        assert GEOD.inv(a.end_lon, a.end_lat, b.start_lon, b.start_lat)[2] < 200
        assert a.end_altitude == pytest.approx(b.start_altitude, abs=1)


class TestStraight:
    def test_distance_and_duration(self, er2):
        b = airborne(er2).fly(distance=200 * KM)
        assert distance_km(b.sequence[0], b.position) == pytest.approx(200)
        plan = airborne(er2).fly(duration=20 * MIN).plan()
        assert plan.time_to_segment.sum() == pytest.approx(20, abs=0.01)

    @pytest.mark.parametrize("heading", [90.0, 270.0, 0.0])
    def test_duration_in_wind(self, er2, heading):
        plan = airborne(er2, heading, **WEST_WIND).fly(duration=20 * MIN).plan()
        assert plan.time_to_segment.sum() == pytest.approx(20, abs=0.05)

    def test_speed_applies_to_one_leg(self, er2):
        plan = airborne(er2).fly(distance=100 * KM, speed=300 * ureg.knot).fly(
            distance=100 * KM).plan()
        assert plan.time_to_segment[0] == pytest.approx(100 / 1.852 / 300 * 60, rel=1e-3)
        assert plan.time_to_segment[1] < plan.time_to_segment[0]

    @pytest.mark.parametrize("target", [(30.5, -131.0), (28.0, -130.5), (31.0, -129.9)])
    def test_fly_to_arrives_without_kinks(self, er2, target):
        b = airborne(er2).fly_to(target)
        assert distance_km(b.position, Waypoint(*target, 0.0)) < 0.001
        turned, end = b.sequence[-2:]
        bearing = GEOD.inv(turned.longitude, turned.latitude, end.longitude, end.latitude)[0]
        assert (bearing - turned.heading + 180) % 360 - 180 == pytest.approx(0, abs=0.01)

    def test_fly_to_changes_altitude_at_the_right_end(self, er2):
        up = airborne(er2, altitude=50_000).fly_to((30.0, -120.0), altitude=60_000 * FT).plan()
        assert list(up.segment_type[-2:]) == ["climb", "transit"]
        down = airborne(er2).fly_to((30.0, -120.0), altitude=50_000 * FT).plan()
        assert list(down.segment_type[-2:]) == ["transit", "descent"]
        assert down.end_altitude.iloc[-1] == pytest.approx(50_000)

    def test_fly_to_inside_turning_circle(self, er2):
        b = airborne(er2)
        lon, lat, _ = GEOD.fwd(-130.0, 30.0, 180.0, 3000)
        with pytest.raises(HyPlanValueError, match="turning circle"):
            b.fly_to((lat, lon))


class TestTurns:
    @pytest.mark.parametrize("angle", [30, -90, 180, -270, 360])
    def test_turn_geometry_and_time(self, er2, angle):
        b = airborne(er2, 90.0).turn(angle, radius=30 * KM)
        assert (b.position.heading - (90 + angle) + 180) % 360 - 180 == pytest.approx(0, abs=1e-6)
        assert distance_km(b.sequence[0], b.position) == pytest.approx(
            60 * abs(math.sin(math.radians(angle / 2))), abs=0.1)
        plan = b.plan()
        assert set(plan.segment_type) == {"turn"}
        assert plan["distance"].sum() * 1.852 == pytest.approx(
            30 * math.radians(abs(angle)), rel=1e-3)
        speed = er2.cruise_speed_at(60_000 * FT).m_as(ureg.knot)
        assert plan.time_to_segment.sum() == pytest.approx(
            plan["distance"].sum() / speed * 60, rel=1e-6)

    def test_side(self, er2):
        assert airborne(er2, 90.0).turn(90).position.latitude < 30
        assert airborne(er2, 90.0).turn(-90).position.latitude > 30

    @pytest.mark.parametrize("direction, degrees", [
        (None, 20), ("right", 20), ("left", 340)])
    def test_turn_to(self, er2, direction, degrees):
        b = airborne(er2, 350.0).turn_to(10, direction=direction, radius=30 * KM)
        assert b.position.heading == pytest.approx(10)
        assert b.plan()["distance"].sum() * 1.852 == pytest.approx(
            30 * math.radians(degrees), rel=1e-3)

    def test_turn_to_current_heading_does_nothing(self, er2):
        assert len(airborne(er2, 350.0).turn_to(350.0, direction="left").sequence) == 1

    def test_circle_takes_longer_in_wind(self, er2):
        still = airborne(er2).circle().plan().time_to_segment.sum()
        b = airborne(er2, **WEST_WIND).circle()
        assert distance_km(b.sequence[0], b.position) < 0.1
        assert b.plan().time_to_segment.sum() > still

    def test_radius_too_tight(self, er2):
        with pytest.raises(HyPlanValueError, match="radius of at least"):
            airborne(er2).turn(90, radius=1 * KM)

    def test_lawnmower_legs_are_parallel(self, er2):
        b = airborne(er2, 0.0)
        for side in (90, -90):
            b.fly(distance=200 * KM).turn(side).fly(distance=20 * KM).turn(side)
        assert b.position.heading == pytest.approx(0, abs=1)
        assert b.position.latitude == pytest.approx(30, abs=0.05)
        assert_continuous(b.plan())


class TestAltitude:
    def test_climb_uses_the_profile_time(self, er2):
        expected = er2._climb(45_000 * FT, 60_000 * FT)[0].m_as(MIN)
        for wind in ({}, WEST_WIND):
            plan = airborne(er2, altitude=45_000, **wind).climb(60_000 * FT).plan()
            assert list(plan.segment_type) == ["climb"]
            assert plan.time_to_segment.sum() == pytest.approx(expected)

    def test_tailwind_lengthens_the_climb(self, er2):
        def length(heading):
            b = airborne(er2, heading, 45_000, **WEST_WIND).climb(60_000 * FT)
            return distance_km(b.sequence[0], b.position)
        assert length(90.0) > 1.2 * length(270.0)

    def test_by_duration(self, er2):
        for name in ("climb", "descend"):
            b = getattr(airborne(er2, altitude=50_000), name)(duration=4 * MIN)
            assert b.plan().time_to_segment.sum() == pytest.approx(4, abs=0.01)

    def test_impossible_changes(self, er2):
        b = airborne(er2)
        for change in (
            lambda: b.climb(50_000 * FT), lambda: b.descend(65_000 * FT),
            lambda: b.climb(75_000 * FT), lambda: b.descend(duration=500 * MIN),
            lambda: b.climb(), lambda: b.fly(),
        ):
            with pytest.raises(HyPlanValueError):
                change()
        assert len(b.sequence) == 1
        assert b.sequence[0].segment_type is None

    def test_spiral_ends_where_it_began(self, er2):
        b = airborne(er2).spiral(45_000 * FT, direction="left")
        assert distance_km(b.sequence[0], b.position) < 0.5
        assert b.position.altitude_msl.m_as(FT) == pytest.approx(45_000)
        plan = b.plan()
        assert set(plan.segment_type) == {"descent"}
        fastest = er2._descend(60_000 * FT, 45_000 * FT)[0].m_as(MIN)
        assert plan.time_to_segment.sum() >= fastest - 0.01


class TestCruiseClimb:
    def test_gains_altitude_at_the_rate(self, er2):
        plan = airborne(er2).cruise_climb(duration=2 * ureg.hour, rate=500 * FT / ureg.hour).plan()
        assert list(plan.segment_type) == ["cruise_climb"]
        assert plan.end_altitude.iloc[-1] == pytest.approx(61_000, abs=10)

    def test_levels_off(self, er2):
        b = airborne(er2).cruise_climb_to(
            (30.0, -115.0), rate=1000 * FT / ureg.hour, max_altitude=61_000 * FT, name="END")
        plan = b.plan()
        assert list(plan.segment_type[-2:]) == ["cruise_climb", "transit"]
        assert plan.time_to_segment.iloc[-2] == pytest.approx(60, abs=0.5)
        assert plan.end_altitude.max() == pytest.approx(61_000)
        assert b.position.name == "END"
        assert distance_km(b.position, Waypoint(30.0, -115.0, 0.0)) < 0.001

    def test_already_at_the_top(self, er2):
        plan = airborne(er2).cruise_climb(distance=100 * KM, max_altitude=60_000 * FT).plan()
        assert list(plan.segment_type) == ["transit"]
        with pytest.raises(HyPlanValueError, match="above the maximum"):
            airborne(er2).cruise_climb(distance=100 * KM, max_altitude=55_000 * FT)

    def test_needs_a_rate(self):
        b = FlightBuilder(KingAirB200(), Waypoint(30.0, -130.0, 90.0, 20_000 * FT))
        with pytest.raises(HyPlanValueError, match="pass rate"):
            b.cruise_climb(distance=100 * KM)

    def test_plain_waypoints(self, er2):
        start = Waypoint(30.0, -130.0, 90.0, 60_000 * FT, segment_type="cruise_climb")
        plan = compute_flight_plan(er2, [start, Waypoint(30.0, -120.0, 90.0, 62_000 * FT)])
        assert list(plan.segment_type) == ["cruise_climb"]
        assert (plan.start_altitude[0], plan.end_altitude[0]) == pytest.approx((60_000, 62_000))

    def test_profile_round_trip(self, er2):
        assert er2.cruise_climb_rate.m_as(FT / ureg.hour) == pytest.approx(280)
        kwargs = _profile_dict_to_kwargs(_aircraft_to_profile_dict(er2))
        assert kwargs["cruise_climb_rate"] == er2.cruise_climb_rate
        assert "cruise_climb_rate" not in load_aircraft_profile("king_air_b200")


class TestWholeFlights:
    @pytest.mark.parametrize("wind", [{}, WEST_WIND, {"wind_speed": 80 * ureg.knot, "wind_direction": 90.0}])
    def test_takeoff_to_landing(self, er2, airport, wind):
        b = FlightBuilder(er2, airport, **wind).takeoff(60_000 * FT, heading=235)
        assert b.position.altitude_msl.m_as(FT) == pytest.approx(60_000)
        b.cruise_climb_to((24.6, -125.2)).hold(5 * MIN).hold(5 * MIN).descend(50_000 * FT)
        so_far = b._minutes
        flown = b.plan()
        assert flown.time_to_segment.sum() == pytest.approx(so_far, rel=1e-3)
        assert list(flown.segment_type[:3]) == ["takeoff", "loiter", "takeoff"]
        assert flown.time_to_segment[flown.segment_type == "loiter"].iloc[-1] == pytest.approx(10)
        plan = b.land().plan()
        assert_continuous(plan)
        assert plan.segment_type.iloc[-1] == "approach"
        with pytest.raises(HyPlanValueError, match="landed"):
            b.fly(distance=10 * KM)

    def test_takeoff_without_holds_toward_a_place(self, er2, airport):
        b = FlightBuilder(er2, airport).takeoff(60_000 * FT, toward=(24.6, -125.2), climb_plan=None)
        assert list(b.plan().segment_type) == ["takeoff"]

    def test_wind_field_matches_constant_wind(self, er2):
        field = ConstantWindField(60 * ureg.knot, 270.0)
        a = airborne(er2, 20.0, **WEST_WIND).fly(distance=300 * KM).turn(90).plan()
        b = airborne(er2, 20.0, wind_source=field).fly(distance=300 * KM).turn(90).plan()
        assert list(a.time_to_segment) == pytest.approx(list(b.time_to_segment))

    @pytest.mark.parametrize("wind", [{}, WEST_WIND])
    def test_add_lines_and_patterns(self, er2, wind):
        line = FlightLine.start_length_azimuth(
            31.0, -128.0, 100 * KM, 20.0, altitude_msl=60_000 * FT, site_name="L1")
        down = spiral((33.0, -125.0), 90.0, 60_000 * FT, 55_000 * FT, 20 * KM, n_turns=1)
        laps = racetrack((35.0, -125.0), 90.0, 55_000 * FT, 60 * KM, n_legs=2, offset=25 * KM)
        b = airborne(er2, **wind)
        for item in (line, down, laps):
            b.add(item)
            assert b._minutes == pytest.approx(b.plan().time_to_segment.sum(), rel=1e-3)
            # The run-out is straight: no loop back onto the heading.
            assert b.plan()["distance"].iloc[-1] < 2.1
        b.turn(90)
        assert_continuous(b.plan())
        assert line.waypoint2.segment_type is None
        assert down.waypoints[-1].segment_type == "pattern"

    def test_misuse(self, er2, airport):
        ground = FlightBuilder(er2, airport)
        for call in (
            lambda: ground.fly(distance=10 * KM), lambda: ground.plan(),
            lambda: ground.takeoff(60_000 * FT),
            lambda: ground.takeoff(1000 * FT, heading=0),
            lambda: ground.takeoff(80_000 * FT, heading=0),
            lambda: airborne(er2).takeoff(60_000 * FT, heading=0),
            lambda: airborne(er2).land(),
            lambda: airborne(er2).circle(direction="up"),
        ):
            with pytest.raises(HyPlanValueError):
                call()
        ground.takeoff(60_000 * FT, heading=0)

    def test_failed_maneuver_changes_nothing(self, er2):
        b = airborne(er2)
        with pytest.raises(HyPlanValueError, match="Changing altitude"):
            b.fly_to((30.5, -130.3), altitude=45_000 * FT)
        assert len(b.sequence) == 1
        assert b.position.segment_type is None
        assert b.position.heading == 90.0
        assert b._minutes == 0

    def test_hold_on_the_starting_waypoint(self, er2):
        start = Waypoint(30.0, -130.0, 90.0, 60_000 * FT, delay=600 * ureg.second)
        b = FlightBuilder(er2, start).fly(duration=10 * MIN)
        assert b._minutes == pytest.approx(20)
        assert b.plan().time_to_segment.sum() == pytest.approx(20)

    def test_plan_without_maneuvers(self, er2):
        b = airborne(er2)
        with pytest.raises(HyPlanValueError, match="no maneuvers yet"):
            b.plan()
        assert list(b.hold(5 * MIN).plan().segment_type) == ["loiter"]

    def test_failures_do_not_use_up_names(self, er2):
        gale = {"wind_speed": 600 * ureg.knot, "wind_direction": 90.0}
        b = airborne(er2, **gale)
        with pytest.raises(HyPlanValueError):
            b.fly(distance=100 * KM)
        assert b._count == 0


def north_wind(knots):
    return {"wind_speed": knots * ureg.knot, "wind_direction": 0.0}


class TestWindAndLatitude:
    """Long legs, strong winds and high latitudes."""

    def start(self, aircraft, lat, lon, heading, altitude=60_000, **wind):
        return FlightBuilder(aircraft, Waypoint(lat, lon, heading, altitude * FT), **wind)

    @pytest.mark.parametrize("from_altitude, rate, top", [
        (60_000, 1000, 61_000), (69_000, 1000, None), (60_000, 280, 60_000)])
    def test_cruise_climb_already_at_the_arrival_altitude(self, er2, from_altitude, rate, top):
        arrive = er2.service_ceiling if top is None else top * FT
        b = airborne(er2, altitude=from_altitude).cruise_climb_to(
            (30.0, -110.0), rate=rate * FT / ureg.hour, arrive_at=arrive, name="END",
            max_altitude=None if top is None else arrive)
        assert distance_km(b.position, Waypoint(30.0, -110.0, 0.0)) < 0.001
        assert b.position.altitude_msl.m_as(FT) == pytest.approx(arrive.m_as(FT), abs=1)
        assert b.position.name == "END"
        assert b.plan()["distance"].min() > 0.001

    @pytest.mark.parametrize("heading", [90.0, 270.0])
    def test_rhumb_descent_uses_the_wind_on_the_line(self, er2, heading):
        wind = {"wind_speed": 100 * ureg.knot, "wind_direction": 270.0}
        b = airborne(er2, heading, **wind).fly_rhumb_to((30.5, -122.0), altitude=10_000 * FT)
        assert distance_km(b.position, Waypoint(30.5, -122.0, 0.0)) < 0.001
        assert b.position.altitude_msl.m_as(FT) == pytest.approx(10_000)

    def test_rhumb_climb_without_room(self, er2):
        b = airborne(er2, altitude=30_000)
        with pytest.raises(HyPlanValueError, match="Changing altitude"):
            b.fly_rhumb_to((30.0, -129.0), altitude=60_000 * FT)
        assert len(b.sequence) == 1
        assert (b.position.heading, b._minutes, b._count) == (90.0, 0, 0)

    def test_rhumb_climb_with_just_enough_room(self, er2):
        """The climb ends too near the destination to line up again."""
        lon, lat, _ = GEOD.fwd(-130.0, 30.0, 90.0, 190_000)
        b = airborne(er2, altitude=30_000).fly_rhumb_to((lat, lon), altitude=60_000 * FT)
        assert list(b.plan().segment_type) == ["climb", "transit"]

    def test_rhumb_max_altitude_needs_a_rate(self, er2):
        with pytest.raises(HyPlanValueError, match="needs a cruise_climb_rate"):
            airborne(er2).fly_rhumb_to((31.0, -125.0), max_altitude=62_000 * FT)

    @pytest.mark.parametrize("lat", [30.0, 60.0, 80.0, 84.9])
    def test_rhumb_stays_near_the_line(self, lat):
        points = [(lat, 0.0), *_rhumb_points((lat, 0.0), (lat, 30.0))]
        for a, b in pairwise(points):
            middle = GEOD.npts(a[1], a[0], b[1], b[0], 1)[0][1]
            assert abs(middle - lat) * 111.7 < 0.5

    def test_descent_uses_the_wind_where_it_is_flown(self, er2):
        plan = self.start(er2, 50.0, -60.0, 90.0, **north_wind(100)).fly_to(
            (50.0, 20.0), altitude=10_000 * FT).plan()
        down = plan.iloc[-1]
        assert down.segment_type == "descent"
        minutes, still = er2._descend(60_000 * FT, 10_000 * FT)
        assert down.groundspeed_kts - down.tailwind_kts == pytest.approx(
            (still / minutes).m_as(ureg.knot), abs=5)

    @pytest.mark.parametrize("lat", [30.0, 60.0, 80.0])
    @pytest.mark.parametrize("fly", [
        lambda b: b.circle(10), lambda b: b.circle(radius=50 * KM),
        lambda b: b.turn(-360), lambda b: b.spiral(20_000 * FT)])
    def test_whole_circles_close(self, er2, lat, fly):
        b = self.start(er2, lat, -130.0, 0.0)
        fly(b)
        assert distance_km(b.sequence[0], b.position) < 0.001
        assert b.position.heading == pytest.approx(0, abs=1e-6)

    @pytest.mark.parametrize("angle", [90, 180, -270])
    def test_turns_end_on_the_heading_asked_for(self, er2, angle):
        b = self.start(er2, 75.0, 10.0, 0.0).turn(angle)
        assert b.position.heading == pytest.approx(angle % 360)
        assert b.plan().end_heading.iloc[-1] == pytest.approx(angle % 360)

    def test_long_turn_toward_ends_pointing_at_the_place(self, er2):
        lon, lat, _ = GEOD.fwd(0.0, 75.0, 329.3, 18_800)
        plan = self.start(er2, 75.0, 0.0, 201.1).fly_to((lat, lon)).plan()
        assert list(plan.segment_type) == ["turn", "turn", "transit"]
        assert plan.end_heading[1] == pytest.approx(plan.start_heading[2], abs=0.01)

    @pytest.mark.parametrize("hours", [1, 3, 6])
    @pytest.mark.parametrize("move", ["fly", "cruise_climb"])
    def test_timed_legs_last_the_time(self, er2, hours, move):
        b = self.start(er2, 50.0, 0.0, 90.0, **north_wind(100))
        getattr(b, move)(duration=hours * ureg.hour)
        assert b.plan().time_to_segment.sum() == pytest.approx(60 * hours, abs=0.1)


class TestPossible:
    """Maneuvers the aircraft cannot do raise and change nothing."""

    @pytest.mark.parametrize("aircraft, low, high", [
        (NASA_WB57, 12_000, 48_000), (KingAirB200, 7_000, 28_000)])
    @pytest.mark.parametrize("up", [True, False])
    def test_rate_limit(self, aircraft, low, high, up):
        plane = aircraft()
        start, end = (low, high) if up else (high, low)
        own = (plane._climb if up else plane._descend)(start * FT, end * FT)[0]
        b = airborne(plane, altitude=start)
        move = b.climb if up else b.descend
        with pytest.raises(HyPlanValueError, match="that fast"):
            move(end * FT, rate=1.05 * (high - low) * FT / own)
        with pytest.raises(HyPlanValueError, match="that fast"):
            b.fly(duration=own / 1.05, altitude=end * FT)
        assert len(b.sequence) == 1
        move(end * FT, rate=0.99 * (high - low) * FT / own)
        assert b.plan().time_to_segment.sum() == pytest.approx(own.m_as(MIN) / 0.99, rel=1e-3)

    def test_gradual_change_in_too_short_a_leg(self, er2):
        b = airborne(er2, altitude=30_000)
        with pytest.raises(HyPlanValueError, match="that fast"):
            b.fly_to((30.0, -129.0), altitude=60_000 * FT, level_change="gradual")
        assert len(b.sequence) == 1

    @pytest.mark.parametrize("fly", [
        lambda b: b.cruise_climb(distance=500 * KM, rate=600_000 * FT / MIN),
        lambda b: b.cruise_climb(
            duration=10 * ureg.hour, rate=1400 * FT / ureg.hour, max_altitude=75_000 * FT),
        lambda b: b.follow([(30.0, -128.0, 60_000 * FT), (30.0, -126.0, 71_000 * FT)]),
        lambda b: b.follow([(30.0, -129.9, 5_000 * FT)]),
        lambda b: b.circle(climb_rate=50_000 * FT / MIN),
        lambda b: b.circle(climb_rate=-100 * FT / MIN),
    ])
    def test_impossible(self, er2, fly):
        b = airborne(er2)
        with pytest.raises(HyPlanValueError):
            fly(b)
        assert len(b.sequence) == 1
        assert (b.position.heading, b._minutes, b._count) == (90.0, 0, 0)

    def test_steep_route_leg_takes_the_profile_time(self, er2):
        own = er2._descend(60_000 * FT, 50_000 * FT)[0].m_as(MIN)
        lon, lat, _ = GEOD.fwd(
            -130.0, 30.0, 90.0, own / 2 * 60 * er2.cruise_speed_at(55_000 * FT).m_as("m/s"))
        b = airborne(er2).follow([(lat, lon, 50_000 * FT)])
        assert b.plan().time_to_segment.sum() == pytest.approx(own)

    @pytest.mark.parametrize("wind_from", [0.0, 90.0, 180.0, 270.0])
    def test_wind_does_not_rule_out_a_route(self, er2, wind_from):
        """Part of the Edwards let-down, which is about twice as steep as the ER-2's own."""
        wind = {"wind_speed": 120 * ureg.knot, "wind_direction": wind_from}
        room = er2._descend(12_700 * FT, 5_800 * FT)[1].m_as(ureg.meter)
        lon, lat, _ = GEOD.fwd(-130.0, 30.0, 180.0, room / 2)
        b = airborne(er2, altitude=12_700, **wind).follow([(lat, lon, 5_800 * FT)])
        assert b.plan().time_to_segment.sum() == pytest.approx(b._minutes)

    def test_route_from_a_track(self, er2):
        """Small altitude steps between close points, and a ceiling in meters."""
        b = airborne(er2, altitude=5_000).follow(
            [(30.0 + 0.002 * i, -130.0, (5_000 + i % 2 * 90) * FT) for i in range(1, 6)])
        assert len(b.sequence) == 6
        airborne(er2).follow([(30.0, -120.0, 21_336.0 * ureg.meter)])

    @pytest.mark.parametrize("move", ["fly", "cruise_climb"])
    def test_duration_past_halfway_around_the_world(self, er2, move):
        b = airborne(er2)
        with pytest.raises(HyPlanValueError, match="shorter duration"):
            getattr(b, move)(duration=40 * ureg.hour)
        assert len(b.sequence) == 1


def test_docs_lawnmower_spacing(er2):
    b = airborne(er2, 0.0, 62_000)
    points = []
    for side in (90, -90, 90):
        b.fly(distance=200 * KM)
        points.append(b.position)
        b.turn(side, radius=15 * KM).fly(distance=20 * KM).turn(side, radius=15 * KM)
    points.append(b.position)
    for a, c in pairwise(points):
        mid = (a.latitude + c.latitude) / 2
        east = GEOD.inv(a.longitude, mid, c.longitude, mid)[2] / 1000
        assert east == pytest.approx(50, abs=1)
