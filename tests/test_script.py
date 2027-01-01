"""Tests for flights written as editable steps."""

import datetime
import math
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from pyproj import Geod

import hyplan.script
from hyplan.aircraft import NASA_ER2, NASA_P3
from hyplan.exceptions import HyPlanValueError
from hyplan.flight_line import FlightLine
from hyplan.flight_patterns import polygon, racetrack
from hyplan.planning import compute_flight_plan
from hyplan.script import (
    STEP_KINDS,
    FlightScript,
    Place,
    evaluate,
    resolve_places,
)
from hyplan.units import ureg
from hyplan.waypoint import Waypoint

GEOD = Geod(ellps="WGS84")
FT = ureg.feet
TAKEOFF = datetime.datetime(2027, 6, 15, 16, tzinfo=datetime.timezone.utc)
START = Waypoint(36.0, -120.0, 90.0, 60_000 * FT, name="start")


@pytest.fixture(scope="module")
def er2():
    return NASA_ER2()


def airport(code, lat=34.9, lon=-117.9):
    return SimpleNamespace(
        latitude=lat, longitude=lon, elevation=2300 * FT, icao_code=code, name=code)


@pytest.fixture(autouse=True)
def airports(monkeypatch):
    monkeypatch.setattr(hyplan.script, "Airport", airport)


def script(*steps, start=START, **places):
    return FlightScript("test", list(steps), {
        n: Place(formula=p) if isinstance(p, str) else Place(*p) for n, p in places.items()},
        start=start, takeoff_time=TAKEOFF)


def nmi(a, b):
    return GEOD.inv(a[1], a[0], b[1], b[0])[2] / 1852


class TestExpressions:
    @pytest.mark.parametrize("text, value", [
        ("= 3 + 45.0/3", 18), ("=(4+5)*2 - $A*$B/5.0 + 1", 17), ("8 % 3", 2), ("3 ^ 2", 9),
        ("!0", 1), ("!3", 0), ("2 != 1", 1), ("3 && 0", 0), ("3 || 0", 1), ("3 >= 3", 1),
        ("cos(60)", 0.5), ("arctan(1)", 45), ("TRUNC(2.7)", 2), ("max(A, B, 7)", 7), ("-A", -2),
        ("distance(P, offset(P, 60, 45))", 60), ("bearing(P, offset_km(P, 9, 45))", 45),
        ("lat(point(12, 200))", 12), ("lon(point(12, 200))", -160), ("lat('P-1')", 5)])
    def test_values(self, text, value):
        names = {"A": 2.0, "B": 5.0, "P": (36.0, -119.0), "P-1": (5.0, 5.0)}
        assert evaluate(text, names.__getitem__) == pytest.approx(value)

    @pytest.mark.parametrize("text, value", [
        ("!A == 1", 0), ("2 * !A", 0), ("B == !A", 1), ("!B == 1", 1), ("A && !B", 1),
        ("not A == 1", 1), ("round(2.345, 2)", 2.35), ("round(2.6)", 3)])
    def test_not_binds_tightly(self, text, value):
        assert evaluate(text, {"A": 5.0, "B": 0.0}.__getitem__) == pytest.approx(value, abs=0.006)

    @pytest.mark.parametrize("text", [
        "-" * 5000 + "1", "+".join("1" * 20_000), "", "1/0", "9**9**9", "sqrt(0-1)", "open('x')", "P + 1", "[1]", "a.b", "offset(1, 2, 3)",
        "(lambda: 1)()", "1 if 1 else 2", "x := 3", "sin()"])
    def test_refused(self, text):
        with pytest.raises(HyPlanValueError, match="cannot work out"):
            evaluate(text, lambda n: (1.0, 2.0))

    def test_linked_places(self):
        places = {"B": Place(formula="offset(a, 60, 90)"), "A": Place(36, 241),
                  "C": Place(formula="between(A, B, 0.5)")}
        found = resolve_places(places)
        assert found["A"] == (36, -119)
        assert nmi(found["A"], found["C"]) == pytest.approx(30, abs=1e-3)
        places["A"].formula = "offset(C, 1, 1)"
        with pytest.raises(HyPlanValueError, match="in a circle: B > A > C > A"):
            resolve_places(places)
        with pytest.raises(HyPlanValueError, match="'X' is not defined"):
            resolve_places({"A": Place(formula="offset(X, 1, 1)")})


class TestObjects:
    """A script of HyPlan objects is planned just as compute_flight_plan does."""

    def test_same_plan(self, er2):
        line = FlightLine.start_length_azimuth(
            36, -119, 80 * ureg.km, 30, 60_000 * FT, site_name="L1")
        point = Waypoint(37, -118.5, 200, 58_000 * FT, name="P", delay=5 * ureg.minute)
        sequence = [line, point, racetrack((36.5, -118), 90, 60_000 * FT, 50 * ureg.km, 2, 20 * ureg.km)]
        home = airport("KEDW")
        want = compute_flight_plan(
            er2, sequence, takeoff_airport=home, return_airport=home, takeoff_time=TAKEOFF)
        s = FlightScript.from_sequence(sequence, start=home, finish=home, takeoff_time=TAKEOFF)
        run = FlightScript.from_dict(s.to_dict()).fly(er2)
        plan = run.plan()
        assert plan.time_to_segment.to_numpy() == pytest.approx(want.time_to_segment.to_numpy())
        assert [m.step for m in run.marks] == [0, 1, 2]
        assert run.marks[0].end_min - run.marks[0].start_min == pytest.approx(
            plan[plan.segment_type == "flight_line"].time_to_segment.iloc[0])
        assert run.marks[1].latitude == pytest.approx(37)
        assert run.marks[2].end_min < plan.time_to_segment.sum()

    def test_headings_follow_the_longer_leg(self, er2):
        s = script(*(
            {"do": "waypoint", "at": at, "altitude_ft": 60_000}
            for at in ([36, -119], [36, -117], [36.1, -117], [36.1, -119])), start=None)
        headings = [w.heading for w in s.fly(er2).sequence]
        assert headings == pytest.approx([90, 90, 270, 270], abs=1)

    @pytest.mark.parametrize("hold", [None, 10])
    def test_marks_without_a_start(self, er2, hold):
        """The flight begins at its first waypoint, and comes back to it."""
        steps = [{"do": "waypoint", "at": at, "altitude_ft": 60_000}
                 for at in ([36, -119], [36, -117], [37, -117], [36, -119])]
        steps[0]["hold_min"] = hold
        marks = script(*steps, start=None).fly(er2).marks
        assert [m.step for m in marks] == [0, 1, 2, 3]
        assert (marks[0].start_min, marks[0].end_min) == pytest.approx((0, hold or 0))
        times = [m.end_min for m in marks]
        assert times == sorted(set(times))

    def test_partial(self, er2):
        steps = [{"do": "waypoint", "at": at, "altitude_ft": 60_000} for at in ("A", "B", "Nowhere")]
        run = script(*steps, A=(36, -119), B=(36, -117)).fly(er2, partial=True)
        assert (run.problem_step, [m.step for m in run.marks]) == (2, [0, 1])
        assert run.plan().end_lon.iloc[-1] == pytest.approx(-117)
        run = script(steps[2]).fly(er2, partial=True)
        with pytest.raises(HyPlanValueError, match="'Nowhere' is not defined"):
            run.plan()

    def test_one_point_is_not_a_flight(self, er2):
        """The first problem is kept when what is left cannot be flown."""
        steps = [{"do": "waypoint", "at": at, "altitude_ft": 60_000} for at in ([36, -119], "Nowhere")]
        run = script(*steps, start=None).fly(er2, partial=True)
        assert run.problem_step == 1
        with pytest.raises(HyPlanValueError, match="'Nowhere' is not defined"):
            run.plan()
        with pytest.raises(HyPlanValueError, match="only one point"):
            script(steps[0], start=None).fly(er2)

    def test_marks_of_a_pattern_without_a_start(self, er2):
        """A polygon ends where it began."""
        loop = polygon(center=(36, -119), heading=0, altitude=60_000 * FT,
                       radius=40 * ureg.nautical_mile, n_sides=4)
        run = script(
            {"do": "pattern", "pattern": loop.to_dict()},
            {"do": "waypoint", "at": [38, -119], "altitude_ft": 60_000}, start=None).fly(er2)
        ends = run.plan().time_to_segment.cumsum()
        assert [m.step for m in run.marks] == [0, 1]
        assert (run.marks[0].start_min, run.marks[0].end_min) == pytest.approx((0, ends.iloc[-2]))

    def test_waypoints_among_maneuvers(self, er2):
        """Another kind of step must not change where and how high waypoints are."""
        run = script(
            {"do": "set", "variable": "x", "value": 1},
            {"do": "waypoint", "at": [36, -119], "altitude_ft": 60_000, "heading": 90},
            {"do": "waypoint", "at": [36, -119], "altitude_ft": 50_000}).fly(er2)
        last = run.marks[-1]
        assert (last.latitude, last.longitude) == pytest.approx((36, -119), abs=0.01)
        assert last.altitude_ft == pytest.approx(50_000)
        assert not run.messages
        run = script(
            {"do": "set", "variable": "x", "value": 1},
            {"do": "waypoint", "at": [36, -119], "altitude_ft": 60_000, "heading": 0}).fly(er2)
        assert "headings are not used" in run.messages[0]

    def test_mixed_with_maneuvers(self, er2):
        s = script(
            {"do": "waypoint", "at": "A", "altitude_ft": 60_000, "hold_min": 4},
            {"do": "line", "from": "B", "to": "=offset(B, 50, 0)", "altitude_ft": 60_000},
            {"do": "pattern", "pattern": polygon((38, -117), 0, 60_000 * FT, 80 * ureg.km).to_dict()},
            {"do": "spiral", "altitude_ft": 50_000}, {"do": "land"},
            start=airport("KEDW"), A=(36, -119), B="offset(A, 60, 90)")
        run = s.fly(er2)
        plan = run.plan()
        assert plan.segment_type.iloc[0] == "takeoff"
        assert {"flight_line", "loiter", "approach"} <= set(plan.segment_type)
        landing = plan[plan.segment_name == "Return"].time_to_segment.sum()
        assert run.marks[-2].end_min == pytest.approx(
            plan.time_to_segment.sum() - landing, abs=0.5)


class TestControl:
    def flown(self, aircraft, *steps, **places):
        run = script(*steps, **places).fly(aircraft)
        return [m.step for m in run.marks], run

    def test_repeat_for_while(self, er2):
        step = {"do": "fly", "distance_nmi": 10}
        done, _ = self.flown(er2, {"do": "repeat", "times": 3}, step, {"do": "end_repeat"})
        assert done == [1, 1, 1]
        done, run = self.flown(
            er2, {"do": "for", "variable": "i", "start": 3, "stop": 1, "by": -1},
            {"do": "fly", "distance_nmi": "=i*10"}, {"do": "end_for"})
        assert done == [1, 1, 1]
        assert run.plan()["distance"].sum() == pytest.approx(60)
        done, _ = self.flown(
            er2, {"do": "while", "test": "minutes < 5"}, step, {"do": "end_while"})
        assert len(done) == math.ceil(5 / (10 / 400 * 60))
        done, _ = self.flown(er2, {"do": "repeat", "times": 0}, step, {"do": "end_repeat"}, step)
        assert done == [3]
        done, _ = self.flown(
            er2, {"do": "set", "variable": "n", "value": 0}, {"do": "repeat"},
            {"do": "set", "variable": "n", "value": "=n + 1"}, step,
            {"do": "end_repeat", "until": "n == 2"})
        assert done == [0, 2, 3, 2, 3]

    def test_if_else_go_to(self, er2):
        def branch(level):
            return self.flown(
                er2, {"do": "set", "variable": "level", "value": level},
                {"do": "if", "test": "altitude_ft > level"}, {"do": "fly", "minutes": 1},
                {"do": "else"}, {"do": "fly", "minutes": 2}, {"do": "end_if"},
                {"do": "go_to", "label": "end"}, {"do": "fly", "minutes": 9},
                {"do": "label", "label": "END"}, {"do": "fly", "minutes": 3})[0]

        assert branch(50_000) == [0, 2, 9]
        assert branch(70_000) == [0, 4, 9]

    @pytest.mark.parametrize("steps, message", [
        ([{"do": "repeat", "times": 2}], r"step 1: 'repeat' has no end"),
        ([{"do": "end_if"}], r"step 1: 'end_if' has no start"),
        ([{"do": "if", "test": "1"}, {"do": "else"}, {"do": "else"}, {"do": "end_if"}], "step 3"),
        ([{"do": "for", "variable": "i", "start": 1, "stop": 2}, {"do": "end_while"}], "step 2"),
        ([{"do": "label", "label": "a"}, {"do": "go_to", "label": "a"}], "never end"),
        ([{"do": "go_to", "label": "b"}], "no label 'b'"),
        ([{"do": "stop", "text": "check fuel"}], "check fuel"),
        ([{"do": "nap"}], "no step 'nap'"),
        ([{"do": "fly_to", "to": "Nowhere"}], "'Nowhere' is not defined"),
        ([{"do": "fly_to"}], "to is missing"),
        ([{"do": "set", "variable": "here", "value": 1}], "cannot be used"),
    ])
    def test_problems(self, er2, steps, message):
        with pytest.raises(HyPlanValueError, match=message):
            script(*steps).fly(er2)

    def test_partial(self, er2):
        run = script(
            {"do": "fly", "minutes": 10}, {"do": "climb", "altitude_ft": 90_000},
            {"do": "fly", "minutes": 10}).fly(er2, partial=True)
        assert run.problem_step == 1
        assert "90000 ft" in run.problem or "step 2 (climb)" in run.problem
        assert run.plan().time_to_segment.sum() == pytest.approx(10, abs=0.1)

    @pytest.mark.parametrize("steps, message", [
        ([{"do": "repeat", "times": 2}, {"do": "label", "label": "a"}, {"do": "end_repeat"}],
         "repeat was entered from outside"),
        ([{"do": "for", "variable": "i", "start": 1, "stop": 2}, {"do": "label", "label": "a"},
          {"do": "end_for"}], "count was entered from outside"),
        ([{"do": "label", "label": "a"}, {"do": "fly_to", "to": [None, None]}], "to must be a number"),
        ([{"do": "label", "label": "a"}, {"do": "set", "variable": "i", "value": [1, 2]}],
         "value must be a number"),
        ([{"do": "label", "label": "a"}, {"do": "set", "variable": "i", "value": "-" * 5000 + "1"}],
         "cannot work out"),
        ([{"do": "label", "label": "a"}, {"do": "fly", "minutes": [1]}], "minutes must be a number"),
        ([{"do": "label", "label": "a"}, {"do": "pattern", "pattern": {}}], "pattern cannot be read"),
        ([{"do": "label", "label": "a"}, {"do": "pattern", "pattern": {
            "kind": "polygon", "name": "p", "params": {}, "waypoints": [1]}}], "pattern cannot be read"),
        ([{"do": "label", "label": "a"}, {"do": "fly", "minutes": 1, "speed_factor": 0}], "above 0"),
    ])
    def test_partial_keeps_the_steps_before(self, er2, steps, message):
        run = script(
            {"do": "fly", "minutes": 5}, {"do": "go_to", "label": "a"}, *steps).fly(er2, partial=True)
        assert re.search(message, run.problem)
        assert run.problem_step in (3, 4)
        assert run.plan().time_to_segment.sum() == pytest.approx(5, abs=0.1)

    @pytest.mark.parametrize("steps, places, step", [
        ([{"do": "fly", "minutes": 5}, {"do": "repeat", "times": 2}], {}, 1),
        ([{"do": "fly", "minutes": 5}], {"A": "offset(Z, 1, 1)"}, None)])
    def test_partial_when_nothing_can_be_flown(self, er2, steps, places, step):
        run = script(*steps, **places).fly(er2, partial=True)
        assert run.problem and run.problem_step == step
        with pytest.raises(HyPlanValueError, match=re.escape(run.problem)):
            run.plan()

    @pytest.mark.parametrize("start, message", [
        (None, "no starting point"), (Waypoint(36, -119, 0), "needs an altitude"),
        (Waypoint(36, -119, 0, 60_000 * FT), "'Nowhere' is not defined")])
    def test_partial_without_a_first_leg(self, er2, start, message):
        run = script({"do": "fly_to", "to": "Nowhere"}, start=start).fly(er2, partial=True)
        assert re.search(message, run.problem)
        with pytest.raises(HyPlanValueError, match=message):
            run.plan()

    def test_capitals_do_not_matter(self, er2):
        _, run = self.flown(
            er2, {"do": "set_place", "place": "b", "at": [37, -118]}, {"do": "fly_to", "to": "B"},
            {"do": "fly", "minutes": 10}, {"do": "fly_to", "to": "b"},
            {"do": "fly", "minutes": 10}, {"do": "fly_to", "to": "=b"},
            {"do": "set", "variable": "MINUTES", "value": 7},
            {"do": "show", "text": "m", "value": "MINUTES"},
            {"do": "show", "text": "h", "value": "HERE"}, B=(36, -118))
        assert [m.latitude for m in run.marks if m.step in (1, 3, 5)] == pytest.approx([37] * 3)
        assert run.messages == ["m = 7", "h = 37.0000, -118.0000"]

    def test_wind_with_a_builder(self, er2):
        builder = script({"do": "fly", "minutes": 5}).build(er2)
        run = script({"do": "fly", "minutes": 5}).fly(
            er2, builder=builder, wind_speed=50 * ureg.knot, wind_direction=270)
        assert "wind given is not used" in run.messages[0]

    def test_variables_places_and_messages(self, er2):
        _, run = self.flown(
            er2, {"do": "set", "variable": "spot", "value": "=offset(A, 100, 0)"},
            {"do": "set_place", "place": "Z", "at": "=between(A, spot, 0.5)"},
            {"do": "fly_to", "to": "Z"}, {"do": "show", "text": "left", "value": "distance(here, A)"},
            {"do": "show"}, {"do": "note", "text": "x"}, A=(36, -118))
        assert run.messages[0] == "left = 50"
        assert "60,000 ft" in run.messages[1]
        assert run.sequence[-1].name == "Z"

    def test_defaults(self, er2):
        _, run = self.flown(
            er2, {"do": "defaults", "speed_kt": 300}, {"do": "fly", "distance_nmi": 50},
            {"do": "fly", "distance_nmi": 50, "speed_kt": 400},
            {"do": "defaults", "clear": True}, {"do": "fly", "distance_nmi": 50})
        assert list(run.plan().time_to_segment)[:2] == pytest.approx([10, 7.5])
        assert run.plan().time_to_segment.iloc[2] < 8


    def test_default_speed_factor_applies_to_waypoints(self, er2):
        def minutes(factor):
            return script(
                {"do": "defaults", "speed_factor": factor},
                {"do": "waypoint", "at": [36, -118], "altitude_ft": 60_000},
            ).fly(er2).plan().time_to_segment.sum()

        assert minutes(0.8) == pytest.approx(minutes(1) / 0.8, rel=0.01)


@pytest.mark.parametrize("at, want", [
    ("KNUQ", "KNUQ"), ([37.4, -121.95], "KSJC"), ("=here", "KSJC"), ("NEAR", "KSJC"), ("", "KSJC")])
def test_landing_airport(monkeypatch, er2, at, want):
    """A code means that airport, even one close to the departure airport."""
    spots = {"KSJC": (37.363, -121.929), "KNUQ": (37.416, -122.049)}
    monkeypatch.setattr(hyplan.script, "Airport", lambda code: airport(code, *spots[code]))
    home = hyplan.script.Airport("KSJC")
    builder = script(
        {"do": "takeoff", "altitude_ft": 3000, "heading": 300},
        {"do": "land", "at": at}, start=home, NEAR=(37.416, -122.049)).build(er2)
    assert builder.return_airport.icao_code == want


class TestManeuvers:
    """The longer maneuvers end where and when they should."""

    def fly(self, *steps, altitude=20_000, **places):
        start = Waypoint(36.0, -120.0, 90.0, altitude * FT)
        return script(*steps, start=start, **{"A": (36, -115), **places}).fly(NASA_P3())

    def test_crenellate(self):
        run = self.fly({"do": "crenellate", "low_ft": 5000, "high_ft": 10_000, "times": 3, "to": "A"})
        last, plan = run.marks[-1], run.plan()
        assert (last.latitude, last.longitude, last.altitude_ft) == pytest.approx((36, -115, 5000))
        assert (plan.end_altitude.round() == 10_000).sum() >= 3
        run = self.fly({"do": "crenellate", "low_ft": 5000, "high_ft": 10_000, "times": 2, "minutes": 5})
        level = run.plan()
        level = level[(level.start_altitude - level.end_altitude).abs() < 1]
        assert list(level.time_to_segment) == pytest.approx([5] * 4, abs=0.05)

    def test_dive(self):
        run = self.fly({"do": "dive", "to": "A", "altitude_ft": 2000, "minutes": 6, "position": 0.25})
        plan, last = run.plan(), run.marks[-1]
        assert (last.latitude, last.longitude, last.altitude_ft) == pytest.approx((36, -115, 20_000))
        assert plan.end_altitude.min() == pytest.approx(2000)
        with pytest.raises(HyPlanValueError, match="dive needs"):
            self.fly({"do": "dive", "to": [36, -119.8], "altitude_ft": 2000, "minutes": 6})

    @pytest.mark.parametrize("start", [(36, -120), (36.3, -117.1), (36.05, -117)])
    def test_orbit(self, start):
        s = script(
            {"do": "orbit", "around": "C", "radius_nmi": 20, "minutes": 40, "exit": "A"},
            start=Waypoint(*start, 90.0, 20_000 * FT), C=(36, -117), A=(36, -113))
        run = s.fly(NASA_P3())
        plan = run.plan()
        turning = plan[plan.segment_type == "turn"]
        assert turning.time_to_segment.sum() > 25
        ring = turning[turning.time_to_segment > 5]
        assert [nmi((36, -117), p) for p in zip(ring.end_lat, ring.end_lon, strict=True)] == \
            pytest.approx([20] * len(ring), abs=0.5)
        assert (run.marks[-1].latitude, run.marks[-1].longitude) == pytest.approx((36, -113))

    def test_box_and_racetrack(self):
        run = self.fly({"do": "box", "southwest": [36, -119], "northeast": [37, -118],
                        "minutes": 90, "exit": "A"})
        assert run.marks[-1].longitude == pytest.approx(-115)
        assert run.marks[-1].end_min > 90
        run = self.fly({"do": "racetrack", "to": "A", "laps": 1, "width_nmi": 20})
        assert run.marks[-1].longitude == pytest.approx(-120, abs=0.05)

    def test_usual_cruise_climb_rate_is_only_for_cruise_climbs(self):
        usual, down = {"do": "defaults", "rate_fpm": 50}, {"do": "descend", "altitude_ft": 15_000}

        def minutes(*steps):
            return self.fly(*steps).plan().time_to_segment.sum()

        assert minutes(usual, down) == pytest.approx(minutes(down))
        assert minutes(usual, {**down, "rate_fpm": 500}) == pytest.approx(10, abs=0.1)
        run = self.fly(usual, {"do": "fly", "minutes": 20, "cruise_climb": True})
        assert run.marks[-1].altitude_ft == pytest.approx(21_000, abs=5)

    @pytest.mark.parametrize("step, end", [
        ({"do": "crenellate", "to": [36, -117], "low_ft": 5000, "high_ft": 10_000, "times": 2,
          "high_share": 0}, 5000),
        ({"do": "crenellate", "to": [36, -117], "low_ft": 5000, "high_ft": 10_000, "times": 2,
          "high_share": 0.1}, 5000),
        ({"do": "dive", "to": [36, -118], "altitude_ft": 10_000, "minutes": 2}, 20_000)])
    def test_room_in_a_tailwind(self, step, end):
        start = Waypoint(36.0, -120.0, 90.0, 20_000 * FT)
        run = script(step, start=start).fly(
            NASA_P3(), wind_speed=80 * ureg.knot, wind_direction=270)
        assert run.marks[-1].altitude_ft == pytest.approx(end, abs=10)
        assert not run.messages

    def test_dive_at_the_end_of_a_leg_in_a_crosswind(self):
        """The heading changes along the leg, and with it the wind from behind."""
        start = Waypoint(36.0, -120.0, 90.0, 20_000 * FT)
        for toward in (0, 180):
            run = script(
                {"do": "dive", "to": [36.5, -118], "altitude_ft": 10_000, "minutes": 2, "position": 1},
                start=start).fly(NASA_P3(), wind_speed=80 * ureg.knot, wind_direction=toward)
            assert run.marks[-1].altitude_ft == pytest.approx(20_000, abs=10)
            assert not run.messages

    @pytest.mark.parametrize("bottom", [20_000, 25_000])
    def test_dive_must_go_down(self, bottom):
        with pytest.raises(HyPlanValueError, match="must be below 20,000 ft"):
            self.fly({"do": "dive", "to": "A", "altitude_ft": bottom, "minutes": 2})

    def test_settings_that_do_not_combine(self):
        leg = {"do": "fly_to", "to": "A", "altitude_ft": 15_000, "level_change": "gradual"}
        assert "constant-bearing" in self.fly({**leg, "path": "constant bearing"}).messages[0]
        cruise = {"cruise_climb": True, "rate_fpm": 50}
        assert "does not cruise climb" in self.fly({**leg, **cruise}).messages[0]
        run = self.fly({"do": "fly", "minutes": 20, "altitude_ft": 21_000, **cruise})
        assert "steadily" in run.messages[0]
        assert not self.fly(leg).messages
        # With no altitude there is nothing to change, so the cruise climb stands.
        run = self.fly({"do": "fly_to", "to": "A", "level_change": "gradual", **cruise})
        assert run.marks[-1].altitude_ft > 21_000
        assert not run.messages

    def test_radius_is_widened(self):
        run = self.fly({"do": "turn", "angle": 90, "radius_nmi": 0.1})
        assert "too tight" in run.messages[0]


def test_files(tmp_path, er2):
    s = script({"do": "fly_to", "to": "B", "comment": "first"}, A=(36, -119), B="offset(A, 60, 90)")
    s.notes, s.version = "two\nlines", "3"
    path = tmp_path / "f.json"
    s.save(path)
    again = FlightScript.load(path)
    assert again.to_dict() == s.to_dict()
    assert again.plan(er2).equals(s.plan(er2))
    for text in ("{}", "no", "[]"):
        path.write_text(text)
        with pytest.raises(HyPlanValueError, match="not a HyPlan flight script"):
            FlightScript.load(path)


def test_start_is_saved_whole(er2):
    start = Waypoint(36, -119, 90, 60_000 * FT, delay=30 * ureg.minute,
                     speed=(200 * ureg.knot).to("meter/second"))
    s = script({"do": "waypoint", "at": [36, -118], "altitude_ft": 60_000}, start=start)
    again = FlightScript.from_dict(s.to_dict())
    assert again.plan(er2).time_to_segment.to_numpy() == pytest.approx(
        s.plan(er2).time_to_segment.to_numpy())
    assert not {"speed_kt", "hold_min", "segment_type"} & set(script().to_dict()["start"])


def test_newer_files_are_refused(tmp_path):
    path = tmp_path / "f.json"
    path.write_text('{"format": "hyplan-script", "format_version": 2}')
    with pytest.raises(HyPlanValueError, match="newer version of HyPlan"):
        FlightScript.load(path)


def test_example_in_the_docs(tmp_path, monkeypatch):
    page = Path(__file__).parents[1] / "docs" / "api" / "script.md"
    code = re.search(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.DOTALL)
    monkeypatch.setattr("hyplan.Airport", airport)
    monkeypatch.chdir(tmp_path)
    found = {}
    exec(code[1], found)
    assert "flight_line" in set(found["plan"].segment_type)
    assert (tmp_path / "ladder.json").exists()


def test_every_kind_has_a_way_to_fly_it():
    control = {"waypoint", "line", "pattern", "repeat", "end_repeat", "for", "end_for", "while",
               "end_while", "if", "else", "end_if", "label", "go_to", "note"}
    for do in set(STEP_KINDS) - control:
        assert hasattr(hyplan.script._Runner, f"do_{do}")


@pytest.mark.parametrize("more", [[], [{"do": "turn_to", "heading": 180}]])
def test_a_line_is_flown_at_its_own_speed(er2, more):
    def minutes(**speed):
        line = {"do": "line", "from": [36, -119], "to": [36, -117], "altitude_ft": 60_000, **speed}
        plan = script(line, *more).plan(er2)
        return plan[plan["segment_type"] == "flight_line"]["time_to_segment"].sum()

    assert minutes(speed_kt=200) == pytest.approx(
        minutes() * er2.cruise_speed_at(60_000 * FT).m_as("knot") / 200, rel=0.01)


def test_speed_factor_applies_to_lines(er2):
    def minutes(factor):
        plan = script(
            {"do": "defaults", "speed_factor": factor},
            {"do": "line", "from": [36, -119], "to": [36, -117], "altitude_ft": 60_000},
            {"do": "turn_to", "heading": 180}).plan(er2)
        return plan[plan["segment_type"] == "flight_line"]["time_to_segment"].sum()

    assert minutes(0.5) == pytest.approx(2 * minutes(1.0), rel=0.01)


@pytest.mark.parametrize("step", [
    {"do": "fly_to", "to": [36, -118], "speed_kt": 0},
    {"do": "waypoint", "at": [36, -118], "altitude_ft": 60_000, "speed_kt": -5},
    {"do": "circle", "turns": 1e6},
    {"do": "circle", "minutes": 1e7},
    {"do": "racetrack", "to": [36, -118], "laps": 1e6, "width_nmi": 20},
])
def test_impossible_speeds_and_counts_are_refused(er2, step):
    with pytest.raises(HyPlanValueError, match=r"above 0|more than 500"):
        script(step).plan(er2)
