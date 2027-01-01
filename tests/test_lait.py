"""Tests for reading and writing Goddard Flight Planner files."""

import datetime
import logging
import math
from types import SimpleNamespace

import pytest
from pyproj import Geod

import hyplan.lait
import hyplan.script
from hyplan.aircraft import NASA_ER2, KingAirB200
from hyplan.exceptions import HyPlanValueError
from hyplan.flight_line import FlightLine
from hyplan.lait import read_lait, to_lait
from hyplan.maneuvers import FlightBuilder
from hyplan.planning import compute_flight_plan
from hyplan.script import FlightScript, Place
from hyplan.units import ureg
from hyplan.waypoint import Waypoint

GEOD = Geod(ellps="WGS84")
FT, KM, MIN = ureg.feet, ureg.km, ureg.minute
TAKEOFF = datetime.datetime(2027, 6, 15, 16, 30, tzinfo=datetime.timezone.utc)

HEADER = """begin flight
fltname='demo'
fltversion='0'
begin flt_ac_er2
type='ER-2'
id='809'
end flt_ac_er2
begin flt_plan ER2 (ER2) 809
takeoff='2027-06-15T16:30'
duration=8
notes=[ 'first, line', "pilot's line" ]
begin init_state
LAT=34.9
LON=242.1
ALT=0.7
end init_state
begin locs
begin G05
type=''
lon=-125.0
lat= 30.0
note='has = and begin in it'
end G05
end locs
"""


@pytest.fixture(scope="module")
def er2():
    return NASA_ER2()


@pytest.fixture(autouse=True)
def airport(monkeypatch):
    """The airport that any position resolves to."""
    edw = SimpleNamespace(
        latitude=34.9, longitude=-117.9, elevation=2300 * FT, icao_code="KEDW", name="Edwards")
    for module in (hyplan.lait, hyplan.script):
        monkeypatch.setattr(module, "_airport_near", lambda lat, lon: edw)
    return edw


def write(tmp_path, steps, header=HEADER, footer="end flt_plan\nend flight\n"):
    lines = ["begin ops"]
    for name, params in steps:
        lines += [f"begin {name}", *(f"{k}={v}" for k, v in params.items()), f"end {name}"]
    path = tmp_path / "demo.flt"
    path.write_text(header + "\n".join([*lines, "end ops\n"]) + footer)
    return path


def macro(tmp_path, steps):
    return read_lait(write(tmp_path, steps, header="begin macro\n", footer="end macro\n"))


def fly(tmp_path, aircraft, steps, heading=90.0, altitude=60_000):
    start = Waypoint(30.0, -130.0, heading, altitude * FT, name="start")
    return macro(tmp_path, steps).build(
        aircraft, builder=FlightBuilder(aircraft, start))


def km_between(a, b):
    return GEOD.inv(a.longitude, a.latitude, b.longitude, b.latitude)[2] / 1000


class TestRead:
    def test_header(self, tmp_path):
        flight = read_lait(write(tmp_path, [("cruise_toloc", {"LOC": "'G05'"})]))
        assert flight.name == "demo"
        assert flight.aircraft_type == "ER-2"
        assert flight.takeoff_time == TAKEOFF
        assert flight.start == pytest.approx((34.9, -117.9))
        assert flight.locations == {"G05": (30.0, -125.0)}
        assert flight.notes == "first, line\npilot's line"
        assert flight.steps == [("cruise_toloc", {"LOC": "G05"})]

    def test_rejects_other_files(self, tmp_path):
        path = tmp_path / "x.flt"
        for text in ("hello\n", "begin flight\nend ops\n", "begin ops\n"):
            path.write_text(text)
            with pytest.raises(HyPlanValueError):
                read_lait(path)

    def test_whole_flight(self, tmp_path, er2):
        plan = read_lait(write(tmp_path, [
            ("takeoff_alt_heading", {"HEADING": 235, "ALT": 17.6784}),
            ("cruise_toloc", {"LOC": "'G05'"}),
            ("landing_alt_spiral", {"ALT": 0}),
        ])).build(er2).plan()
        assert plan.segment_type[0] == "takeoff"
        assert plan.end_altitude[0] == pytest.approx(58_000, abs=1)
        assert "cruise_climb" in set(plan.segment_type)
        assert plan.segment_type.iloc[-1] == "approach"


class TestManeuvers:
    def test_units(self, tmp_path, er2):
        b = fly(tmp_path, er2, [("stlevel_dist", {"DIST": 200})])
        assert km_between(b.sequence[0], b.position) == pytest.approx(200)
        b = fly(tmp_path, er2, [("stlevel_time", {"TIME": 20})])
        assert b.plan().time_to_segment.sum() == pytest.approx(20, abs=0.01)
        b = fly(tmp_path, er2, [("descend_alt", {"ALT": 15.24})])
        assert b.position.altitude_msl.m_as(FT) == pytest.approx(50_000)

    def test_speed_and_boost(self, tmp_path, er2):
        plan = fly(tmp_path, er2, [
            ("stlevel_dist", {"DIST": 180, "SPEED": 150}),
            ("set_parm_defs", {"TAS_BOOST": 1.1}), ("stlevel_dist", {"DIST": 180}),
            ("unset_parm_defs", {"TAS_BOOST": 1}), ("stlevel_dist", {"DIST": 180}),
        ]).plan()
        slow, boosted, normal = plan.time_to_segment
        assert slow == pytest.approx(20)
        assert normal / boosted == pytest.approx(1.1)

    @pytest.mark.parametrize("step, params, heading, south", [
        ("turn_angle", {"ANGLE": 90}, 180, True),
        ("turn_angle", {"ANGLE": -90}, 0, False),
        ("turn_angle", {"ANGLE": 90, "LEFT": 1}, 180, False),
        ("turn_heading", {"HEADING": 180}, 180, True),
        ("circle_deg", {"DEG": 90}, 0, False),  # his circles go left
        ("circle_deg", {"DEG": 90, "RIGHT": 1}, 180, True),
    ])
    def test_turn_directions(self, tmp_path, er2, step, params, heading, south):
        b = fly(tmp_path, er2, [(step, params)])
        assert (b.position.heading - heading + 180) % 360 - 180 == pytest.approx(0, abs=1e-6)
        if params.get("LEFT"):
            assert b.plan()["distance"].sum() > 25  # the long way round
        else:
            assert (b.position.latitude < 30) == south

    def test_loop_with_variables(self, tmp_path, er2):
        b = fly(tmp_path, er2, [
            ("define_hdist", {"VARIABLE": "'$LEG'", "HDIST": 100}),
            ("for", {"VARIABLE": "'$I'", "START": 1, "STOP": 3, "INC": 1}),
            ("stlevel_dist", {"DIST": "'$leg*$I/2'"}), ("next", {}),
        ])
        assert km_between(b.sequence[0], b.position) == pytest.approx(300, rel=1e-3)

    def test_expressions_are_only_arithmetic(self, tmp_path, er2):
        for text in ("'$NOPE'", "'=__import__(1)'", "'=(1).real'", "'=9**9**9'", "'=1/0'"):
            with pytest.raises(HyPlanValueError, match="cannot work out"):
                fly(tmp_path, er2, [("stlevel_dist", {"DIST": text})])

    def test_racetrack(self, tmp_path, er2):
        header = ("begin macro\nbegin locs\nbegin FAR\nlon=-129.0\nlat=30.0\nend FAR\nend locs\n")
        path = write(tmp_path, [
            ("racetrack_loc", {"LOC": "'FAR'", "N": 1, "WIDTH": 60})],
            header=header, footer="end macro\n")
        b = FlightBuilder(er2, Waypoint(30.0, -130.0, 90.0, 60_000 * FT))
        read_lait(path).build(er2, builder=b)
        assert km_between(b.sequence[0], b.position) == pytest.approx(60, abs=1)
        assert b.position.latitude > 30
        assert b.plan()["distance"].sum() * 1.852 == pytest.approx(
            2 * 96.5 + 30 * math.pi, rel=0.01)

    def test_tight_radius_is_widened(self, tmp_path, er2, caplog):
        with caplog.at_level(logging.WARNING):
            fly(tmp_path, er2, [("turn_angle", {"ANGLE": 90, "TURN_RADIUS": 2})])
        assert "too tight" in caplog.text

    def test_no_cruise_climb_rate(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING):
            b = fly(tmp_path, KingAirB200(), [("cruise_dist", {"DIST": 100})], altitude=20_000)
        assert set(b.plan().segment_type) == {"transit"}
        assert "flown level" in caplog.text

    def test_problems_name_the_step(self, tmp_path, er2):
        with pytest.raises(HyPlanValueError, match="loop_the_loop"):
            fly(tmp_path, er2, [("loop_the_loop", {}), ("stlevel_dist", {"DIST": 1})])
        with pytest.raises(HyPlanValueError, match=r"step 2 \(fly_to\).*'NOWHERE'"):
            fly(tmp_path, er2, [
                ("comment", {"NOTE": "'x'"}), ("cruise_toloc", {"LOC": "'NOWHERE'"})])


SAMPLE = [
    ("takeoff_alt_spiral", {"ALT": 13}), ("ascend_turn_toloc", {"LOC": "'G05'"}),
    ("define_hdist", {"VARIABLE": "'$LEG'", "HDIST": 100}),
    ("define_loc", {"LNAME": "'N1'", "LOCBASE": "'G05'", "HEADING": 0, "DIST": "'=$LEG*4'"}),
    ("set_parm_defs", {"TAS_BOOST": 0.95}),
    ("cruise_toloc", {"LOC": "'G05'", "PATH_TYPE": "'rhumb'", "BOOST": 1.2}),
    ("for", {"VARIABLE": "'$I'", "START": 1, "STOP": 2, "INC": 1}),
    ("stlevel_dist", {"DIST": "'=$LEG*$I/2'"}), ("circle_deg", {"DEG": 120}), ("next", {}),
    ("unset_parm_defs", {"TAS_BOOST": 1}),
    ("while", {"TEST": "'=0 && $LEG'"}), ("throw_error", {"MESSAGE": "'no'"}), ("endwhile", {}),
    ("repeat", {}), ("turn_angle", {"ANGLE": 45, "TURN_RADIUS": 40}), ("until", {"TEST": 1}),
    ("if", {"TEST": "'=$LEG > 50'"}), ("stationkeeping", {"TIME": 5}), ("else", {}),
    ("goto", {"LABEL": "'END'"}), ("endif", {}),
    ("cren_time", {"N": 2, "ALT1": 15, "ALT2": 17, "TIME": 4}),
    ("cruise_dive_toloc", {"LOC": "'N1'", "ALT": 14, "TIME": 3, "POSITION": 0.5}),
    ("stnonlevel_time_alt", {"TIME": 30, "ALT": 15}),
    ("cruise_circ", {"CLAT": 30, "CLON": -124, "RADIUS": 60, "TIME": 50, "EXITLOC": "'N1'"}),
    ("circle_climb", {"TIME": 20, "TURN_RADIUS": 30}), ("label", {"LABEL": "'END'"}),
    ("desc_toloc", {"LOC": "'G05'", "FLOOR": 15}), ("print_state", {}),
    ("landing_toloc", {"LOC": "'KEDW'", "ALT": 0}),
]


class TestScript:
    """Every kind of maneuver, as HyPlan steps and back."""

    def test_flies_and_round_trips(self, tmp_path, er2):
        header = HEADER.replace("end locs", "begin KEDW\nlon=-117.9\nlat=34.9\n"
                                "spec='=FROM(G05, 860.5, 50.1)'\nend KEDW\nend locs")
        script = read_lait(write(tmp_path, SAMPLE, header)).to_script()
        assert script.places["KEDW"].formula == "offset_km(G05, 860.5, 50.1)"
        script.places["KEDW"].formula = ""  # the distance above is only roughly right
        run = script.fly(er2)
        assert len([m for m in run.marks if script.steps[m.step]["do"] == "circle"]) == 3
        path = tmp_path / "again.flt"
        to_lait(script, path, er2)
        again = read_lait(path).to_script()
        before, after = run.plan(), again.fly(er2).plan()
        assert len(after) == len(before)
        assert after.time_to_segment.sum() == pytest.approx(before.time_to_segment.sum(), abs=0.1)
        assert after.end_lat.to_numpy() == pytest.approx(before.end_lat.to_numpy(), abs=2e-3)

    @pytest.mark.parametrize("out, back", [
        ("takeoff_edw_dinty", "landing_dinty_edw"), ("takeoff_edw_atlantic", "landing_atlantic_edw")])
    def test_edwards_procedures(self, tmp_path, er2, out, back):
        plan = read_lait(write(tmp_path, [(out, {}), (back, {})])).build(er2).plan()
        assert plan.segment_type.iloc[-1] == "approach"
        assert plan.end_altitude.max() > 50_000

    def test_steps_his_planner_lacks(self, tmp_path):
        script = FlightScript("x", [{"do": "line", "from": [1, 1], "to": [2, 2], "altitude_ft": 9}])
        with pytest.raises(HyPlanValueError, match="no such maneuver"):
            to_lait(script, tmp_path / "x.mflt", "ER-2")


class TestWrite:
    def round_trip(self, tmp_path, plan, aircraft):
        path = tmp_path / "out.flt"
        to_lait(plan, path, aircraft, TAKEOFF, "My flight")
        flight = read_lait(path)
        assert flight.name == "My_flight"
        assert flight.takeoff_time == TAKEOFF
        return flight, flight.build(aircraft).plan()

    def test_built_flight(self, tmp_path, er2, airport):
        plan = (
            FlightBuilder(er2, airport).takeoff(60_000 * FT, heading=235)
            .cruise_climb_to((30.0, -125.0)).spiral(45_000 * FT).climb(62_000 * FT)
            .turn(-90).fly(distance=200 * KM).turn(180).hold(5 * MIN)
            .fly_to((33.0, -124.0), altitude=50_000 * FT).land().plan())
        flight, back = self.round_trip(tmp_path, plan, er2)
        names = [name for name, _ in flight.steps]
        assert names[0] == "takeoff_alt_towardsloc"
        assert names[-1] == "landing_toloc"
        assert {"cruise_toloc", "spiral_alt", "turn_angle", "stationkeeping"} <= set(names)
        assert back.time_to_segment.sum() == pytest.approx(plan.time_to_segment.sum(), abs=1)

    @pytest.mark.parametrize("spacing_km", [40, 22, 6])
    def test_flight_lines(self, tmp_path, er2, airport, spacing_km):
        """Closely spaced lines need turns that overshoot the next line."""
        lines = [
            FlightLine.start_length_azimuth(
                36.0 + spacing_km / 111 * i, -118.4 if i % 2 else -119.5, 100 * KM,
                270.0 if i % 2 else 90.0, altitude_msl=60_000 * FT, site_name=f"L{i}")
            for i in range(4)]
        plan = compute_flight_plan(
            er2, lines, takeoff_airport=airport, return_airport=airport)
        _, back = self.round_trip(tmp_path, plan, er2)
        assert back.time_to_segment.sum() == pytest.approx(
            plan.time_to_segment.sum(), rel=0.06)
        for _, line in plan[plan.segment_type == "flight_line"].iterrows():
            nearest = min(
                GEOD.inv(line.end_lon, line.end_lat, lon, lat)[2]
                for lon, lat in zip(back.end_lon, back.end_lat, strict=True))
            assert nearest < 100

    def test_aircraft_names(self, tmp_path, er2):
        plan = FlightBuilder(er2, Waypoint(30.0, -130.0, 90.0, 60_000 * FT)).fly(
            distance=100 * KM).plan()
        with pytest.raises(HyPlanValueError, match="King Air"):
            to_lait(plan, tmp_path / "x.flt", KingAirB200(), TAKEOFF)
        to_lait(plan, tmp_path / "x.flt", "Gulfstream V", TAKEOFF)
        assert read_lait(tmp_path / "x.flt").aircraft_type == "G-V"
        with pytest.raises(HyPlanValueError):
            to_lait(plan, tmp_path / "x.flt", "Gulfstream VII", TAKEOFF)


def test_builder_additions(er2, airport):
    b = FlightBuilder(er2, airport).takeoff(40_000 * FT, spiral=True)
    assert km_between(b.sequence[0], b.position) < 0.5
    b.turn_toward((30.0, -117.9))
    assert b.position.heading == pytest.approx(180, abs=3)


def level(*steps, altitude_ft=60_000, **more):
    """A script that starts in the air, heading east."""
    return FlightScript(
        "x", list(steps), start=Waypoint(36.0, -120.0, 90.0, altitude_ft * FT, name="start"),
        takeoff_time=TAKEOFF, **more)


A = {"A": Place(36.0, -112.0)}


class TestScriptRoundTrip:
    """What is written flies the same way when it is read back."""

    def back(self, tmp_path, script, aircraft):
        path = tmp_path / "x.flt"
        to_lait(script, path, aircraft)
        return read_lait(path)

    def check(self, tmp_path, script, aircraft):
        flight = self.back(tmp_path, script, aircraft)
        before, after = script.plan(aircraft), flight.to_script().plan(aircraft)
        for column in ("end_lat", "end_lon"):
            assert after[column].iloc[-1] == pytest.approx(before[column].iloc[-1], abs=2e-3)
        assert after.end_altitude.iloc[-1] == pytest.approx(before.end_altitude.iloc[-1], abs=20)
        return flight, after

    @pytest.mark.parametrize("finish, last", [(True, []), (False, [{"do": "land"}])])
    def test_lands(self, tmp_path, er2, airport, finish, last):
        script = FlightScript("x", [
            {"do": "takeoff", "altitude_ft": 60_000, "toward": "A"}, {"do": "fly_to", "to": "A"},
            *last], A, start=airport, finish=airport if finish else None, takeoff_time=TAKEOFF)
        flight, plan = self.check(tmp_path, script, er2)
        assert flight.steps[-1] == ("landing_toloc", {"ALT": 0.0, "LOC": "KEDW"})
        assert plan.segment_type.iloc[-1] == "approach"

    def test_landing_that_depends_on_the_flight(self, tmp_path, er2, airport):
        script = level({"do": "if", "test": 1}, {"do": "land", "at": "A"}, {"do": "end_if"},
                       places=A, finish=airport)
        with pytest.raises(HyPlanValueError, match="finish only if no step lands"):
            to_lait(script, tmp_path / "x.flt", er2)
        with pytest.raises(HyPlanValueError, match="no departure airport"):
            to_lait(level({"do": "land"}), tmp_path / "x.flt", er2)

    @pytest.mark.parametrize("step", [
        {"do": "circle", "turns": 0.25}, {"do": "circle", "minutes": 4},
        {"do": "circle", "minutes": 4, "cruise_climb": True},
        {"do": "spiral", "altitude_ft": 50_000},
        {"do": "racetrack", "to": "A", "laps": 1, "width_nmi": 40},
        {"do": "orbit", "around": "A", "radius_nmi": 30, "minutes": 30, "exit": [38, -117],
         "cruise_climb": True},
        {"do": "turn", "angle": 200}, {"do": "turn", "angle": -270}, {"do": "turn", "angle": 360},
        {"do": "fly_to", "to": ["=36 + 1", -119.0]},
        {"do": "fly_to", "to": "36 30 N, 119 W"},
    ])
    def test_ends_in_the_same_place(self, tmp_path, er2, step):
        self.check(tmp_path, level(step, {"do": "fly", "distance_nmi": 50}, places=A), er2)

    def test_box(self, tmp_path, er2):
        step = {"do": "box", "southwest": "A", "northeast": [38.0, -110.0], "minutes": 60,
                "exit": [39.0, -112.0], "cruise_climb": True}
        flight, _ = self.check(tmp_path, level(step, places=A), er2)
        assert [name for name, _ in flight.steps] == ["cruise_rect"]

    def test_climbs_and_descents(self, tmp_path, er2):
        to = {"do": "fly_to", "to": "A"}
        script = level(
            {**to, "altitude_ft": 50_000}, {**to, "to": "B", "altitude_ft": 45_000},
            {**to, "altitude_ft": 40_000, "level_change": "partial"},
            {**to, "to": "B", "altitude_ft": 48_000, "level_change": "partial"},
            {**to, "altitude_ft": 48_000},
            {**to, "to": "B", "altitude_ft": 60_000, "cruise_climb": True},
            {**to, "altitude_ft": 50_000, "cruise_climb": True},
            altitude_ft=40_000, places={**A, "B": Place(40.0, -112.0)})
        flight, _ = self.check(tmp_path, script, er2)
        assert [name for name, _ in flight.steps] == [
            "ascend_toloc_alt", "descend_toloc_alt", "desc_toloc", "asc_toloc", "stlevel_toloc",
            "cruise_asc_toloc", "cruise_desc_toloc"]
        to_lait(script, tmp_path / "name.flt", "ER-2")
        assert read_lait(tmp_path / "name.flt").steps == flight.steps

    def test_climb_or_descent_unknown(self, tmp_path, er2):
        steps = [{"do": "repeat", "times": 2},
                 {"do": "fly_to", "to": "A", "altitude_ft": 50_000},
                 {"do": "fly_to", "to": [36.0, -120.0]}, {"do": "climb", "altitude_ft": 60_000},
                 {"do": "end_repeat"}]
        with pytest.raises(HyPlanValueError, match="climbs on one pass"):
            to_lait(level(*steps, places=A, altitude_ft=40_000), tmp_path / "x.flt", er2)
        with pytest.raises(HyPlanValueError, match="set the script's start"):
            to_lait(FlightScript("m", steps, A), tmp_path / "x.mflt", er2)

    @pytest.mark.parametrize("value", [
        "=10000 / distance(A, B)", "=distance(A, B) ** 2 / 400",
        "=distance(offset(A, 2 * (30 + 5), 90), point(36 + (1), -118)) / 2"])
    def test_distances(self, tmp_path, er2, value):
        script = level(
            {"do": "set", "variable": "v", "value": value},
            {"do": "fly", "distance_nmi": "=v"}, places={**A, "B": Place(36.5, -113.0)})
        self.check(tmp_path, script, er2)
        assert "**" not in (tmp_path / "x.flt").read_text()

    def test_place_names(self, tmp_path, er2, monkeypatch):
        monkeypatch.setattr(
            hyplan.lait, "Airport", lambda code: SimpleNamespace(latitude=34.9, longitude=-117.9))
        places = {"Mono Lake": Place(38.0, -119.0), "Mono B": Place(38.0, -116.0),
                  "mono_lake": Place(37.0, -119.0), "2nd": Place(formula="offset('Mono B', 60, 0)")}
        script = level(
            {"do": "set_place", "place": "New one", "at": "=offset('Mono Lake', 20, 90)"},
            *({"do": "fly_to", "to": to} for to in (
                "KEDW", "New one", "mono_lake", "2nd", "Mono B", "Mono Lake")), places=places)
        flight = self.back(tmp_path, script, er2)
        assert set(flight.locations) == {"MONO_LAKE", "MONO_LAKE_2", "MONO_B", "P2ND", "KEDW"}
        used = {params["LOC"] for name, params in flight.steps if name == "stlevel_toloc"}
        assert used == {*flight.locations, "NEW_ONE"}
        end = flight.to_script().fly(er2).builder.position
        assert (end.latitude, end.longitude) == pytest.approx((38.0, -119.0))

    def test_names_that_differ_in_capitals(self, tmp_path, er2):
        script = level(
            {"do": "set", "variable": "Leg", "value": 50}, {"do": "fly", "distance_nmi": "=leg"},
            {"do": "fly_to", "to": "b"}, {"do": "fly_to", "to": "a"},
            places={"a": Place(38.0, -119.0), "A": Place(33.0, -117.0), "B": Place(35.0, -118.0)})
        flight, _ = self.check(tmp_path, script, er2)
        assert flight.locations["A"] == (33.0, -117.0)
        assert "$Leg" in flight.steps[1][1]["DIST"]

    def test_moved_place_with_a_bearing_between_places(self, tmp_path, er2):
        script = level(
            {"do": "set_place", "place": "Q", "at": "=offset(A, 20, bearing(A, offset(B, 5, 0)))"},
            {"do": "fly_to", "to": "Q"}, places={**A, "B": Place(38.0, -113.0)})
        flight, _ = self.check(tmp_path, script, er2)
        assert flight.steps[0][1]["DIST"] == "=(20)*1.852"
        assert flight.steps[0][1]["HEADING"] == "=BEARING(A, FROM(B, (5)*1.852, 0))"

    @pytest.mark.parametrize("name, params", [
        ("desc_toloc", {"LOC": "G05", "FLOOR": 0.0}), ("asc_toloc", {"LOC": "G05"})])
    def test_macro_to_the_limit(self, tmp_path, name, params):
        """No starting point is needed to see which way these go."""
        script = macro(tmp_path, [(name, {"LOC": "'G05'"})]).to_script()
        to_lait(script, tmp_path / "m.mflt", "ER-2")
        assert read_lait(tmp_path / "m.mflt").steps == [(name, params)]

    def test_angle_that_may_be_the_long_way(self, tmp_path, er2, caplog):
        to_lait(level({"do": "turn", "angle": "=200 + 70"}), tmp_path / "x.flt", er2)
        assert "turns the shorter way" in caplog.text

    def test_cruise_climb_circle_needs_a_time(self, tmp_path, er2):
        with pytest.raises(HyPlanValueError, match="given as a time"):
            to_lait(level({"do": "circle", "turns": 3.25, "cruise_climb": True}),
                    tmp_path / "x.flt", er2)

    def test_quotes_and_seconds(self, tmp_path, er2):
        script = level({"do": "note", "text": "Lait's \"note\""}, {"do": "hold", "minutes": 1})
        script.takeoff_time = TAKEOFF.replace(second=50)
        flight = self.back(tmp_path, script, er2)
        assert flight.steps[0][1]["NOTE"] == "Lait's \"note\""
        assert flight.takeoff_time == TAKEOFF + datetime.timedelta(minutes=1)


class TestReadDetails:
    def test_variable_coordinates(self, tmp_path, er2):
        script = macro(tmp_path, [
            ("define_var", {"VARIABLE": "'$Q'", "VALUE": 31}),
            ("define_vdist", {"VARIABLE": "'$H'", "VDIST": 15.24}),
            ("stlevel_topnt", {"LAT": "'$Q'", "LON": -128}),
            ("stnonlevel_topnt_alt", {
                "LAT": "'$Q'", "LON": -126, "ALT": "'$H'", "TURN_TYPE": "'instant'"}),
        ]).to_script()
        script.start = Waypoint(30.0, -130.0, 90.0, 60_000 * FT, name="start")
        script.takeoff_time = TAKEOFF
        to_lait(script, tmp_path / "x.flt", er2)
        for s in (script, read_lait(tmp_path / "x.flt").to_script()):
            end = s.fly(er2).builder.position
            assert (end.latitude, end.longitude) == pytest.approx((31, -126))
            assert end.altitude_msl.m_as(FT) == pytest.approx(50_000)

    @pytest.mark.parametrize("name", ["ascend_toloc", "asc_toloc"])
    @pytest.mark.parametrize("lon, low, high", [(-129.5, 50_100, 69_000), (-122, 69_999, 70_001)])
    def test_as_high_as_possible(self, tmp_path, er2, name, lon, low, high):
        flight = macro(tmp_path, [(name, {"LOC": "'FAR'"})])
        flight.locations["FAR"] = (30.0, lon)
        start = Waypoint(30.0, -130.0, 90.0, 50_000 * FT)
        end = flight.build(er2, builder=FlightBuilder(er2, start)).position
        assert low <= end.altitude_msl.m_as(FT) <= high
        script = flight.to_script()
        script.start, script.takeoff_time = start, TAKEOFF
        to_lait(script, tmp_path / "x.flt", er2)
        assert read_lait(tmp_path / "x.flt").steps == [("asc_toloc", {"LOC": "FAR"})]

    def test_ascend_toloc_alt_reaches_the_place(self, tmp_path, er2):
        flight = macro(tmp_path, [("ascend_toloc_alt", {"LOC": "'FAR'", "ALT": 18})])
        flight.locations["FAR"] = (31.0, -125.0)
        end = flight.build(er2, builder=FlightBuilder(
            er2, Waypoint(30.0, -130.0, 90.0, 50_000 * FT))).position
        assert (end.latitude, end.longitude) == pytest.approx((31, -125))

    def test_airport_replaces_the_start(self, tmp_path, er2, airport, monkeypatch):
        def nowhere(lat, lon):
            raise HyPlanValueError("there is no airport")

        monkeypatch.setattr(hyplan.lait, "_airport_near", nowhere)
        flight = read_lait(write(tmp_path, [("takeoff_alt_heading", {"HEADING": 90, "ALT": 15})]))
        assert flight.build(er2, airport=airport).plan().start_lat[0] == pytest.approx(34.9)
        with pytest.raises(HyPlanValueError, match="no airport"):
            flight.build(er2)

    @pytest.mark.parametrize("angle, sides, flown", [
        (90, {"LEFT": 1}, -270), (-90, {"LEFT": 1}, -90), (400, {"LEFT": 1}, -320),
        (360, {"LEFT": 1}, -360), (-90, {"RIGHT": 1}, 270), (270, {}, -90)])
    def test_turn_angles(self, tmp_path, er2, angle, sides, flown):
        ends = []
        for value in (angle, "'$Q'"):
            flight = macro(tmp_path, [
                ("define_var", {"VARIABLE": "'$Q'", "VALUE": angle}),
                ("turn_angle", {"ANGLE": value, **sides})])
            script = flight.to_script()
            script.start, script.takeoff_time = Waypoint(30.0, -130.0, 90.0, 60_000 * FT), TAKEOFF
            to_lait(script, tmp_path / "x.flt", er2)
            for s in (script, read_lait(tmp_path / "x.flt").to_script()):
                plan = s.fly(er2).plan()
                ends.append((plan["distance"].sum(), plan.end_lat.iloc[-1]))
        want = FlightBuilder(er2, Waypoint(30.0, -130.0, 90.0, 60_000 * FT)).turn(flown).plan()
        for end in ends:
            assert end == pytest.approx((want["distance"].sum(), want.end_lat.iloc[-1]), abs=0.02)

    def test_ignored_settings_are_logged(self, tmp_path, caplog):
        flight = macro(tmp_path, [
            ("repeat", {}), ("set_parm_defs", {"TAS_BOOST": 1.1}), ("until", {"TEST": 1}),
            ("cruise_circ", {"CLAT": 30, "CLON": -124, "RADIUS": 60, "TIME": 50, "SPEED": 150}),
            ("asc_toloc", {"LOC": "'G05'", "SPEED": 150})])
        steps = flight.to_script().steps
        assert "set_parm_defs is applied" in caplog.text
        assert "ignores SPEED in cruise_circ" in caplog.text
        assert "in asc_toloc" not in caplog.text
        assert steps[-1]["speed_kt"] == pytest.approx(291.6, abs=0.1)

    def test_macro_on_a_built_flight(self, tmp_path, er2):
        flight = read_lait(write(tmp_path, [("takeoff_alt_heading", {"HEADING": 90, "ALT": 15})]))
        more = macro(tmp_path, [("cruise_dist", {"DIST": 100}), ("stlevel_dist", {"DIST": "'$NO'"})])
        with pytest.raises(HyPlanValueError, match="must be a FlightBuilder"):
            more.build(er2, builder=flight)
        # The step's number is the file's, also with a cruise climb rate.
        with pytest.raises(HyPlanValueError, match=r"step 2 \(fly\)"):
            more.build(er2, builder=flight.build(er2), cruise_climb_rate=50 * FT / MIN)
        more.steps.pop()
        built = more.build(er2, builder=flight.build(er2), cruise_climb_rate=50 * FT / MIN)
        assert built.plan().segment_type.iloc[-1] == "cruise_climb"


@pytest.mark.parametrize("spiral", [True, False])
def test_plan_that_starts_with_a_climb(tmp_path, er2, airport, spiral):
    plan = (
        FlightBuilder(er2, airport).takeoff(40_000 * FT, spiral=True) if spiral else
        FlightBuilder(er2, Waypoint(30.0, -130.0, 90.0, 10_000 * FT)).climb(40_000 * FT)
    ).fly(distance=200 * KM).plan()
    to_lait(plan, tmp_path / "x.flt", er2, TAKEOFF)
    first = read_lait(tmp_path / "x.flt").steps[0][0]
    assert first == ("takeoff_alt_spiral" if spiral else "ascend_alt")


def test_plan_between_waypoints_in_the_air(tmp_path, er2):
    """Its first climb is labeled as a takeoff."""
    plan = compute_flight_plan(er2, [
        Waypoint(36.0, -120.0, 90.0, 40_000 * FT), Waypoint(36.0, -115.0, 90.0, 60_000 * FT)])
    assert plan.segment_type[0] == "takeoff"
    to_lait(plan, tmp_path / "x.flt", er2, TAKEOFF)
    flight = read_lait(tmp_path / "x.flt")
    assert flight.steps[0][0] == "ascend_alt"
    assert flight.build(er2).position.longitude == pytest.approx(-115.0, abs=1e-3)


def test_plan_with_a_steady_descent(tmp_path, er2):
    plan = FlightBuilder(er2, Waypoint(30.0, -130.0, 90.0, 60_000 * FT)).fly_to(
        (30.0, -125.0), altitude=50_000 * FT, level_change="gradual").plan()
    to_lait(plan, tmp_path / "x.flt", er2, TAKEOFF)
    flight = read_lait(tmp_path / "x.flt")
    assert flight.steps[-1][0] == "stnonlevel_toloc_alt"
    assert flight.build(er2).position.altitude_msl.m_as(FT) == pytest.approx(50_000, abs=1)


def test_desc_toloc_descends_at_the_end(tmp_path, er2):
    """His planner stays level until the descent just fits before the place."""
    flight = macro(tmp_path, [("desc_toloc", {"LOC": "'FAR'", "FLOOR": 15})])
    flight.locations["FAR"] = (30.0, -124.0)
    start = Waypoint(30.0, -130.0, 90.0, 60_000 * FT, name="start")
    plan = flight.build(er2, builder=FlightBuilder(er2, start)).plan()
    last = plan.iloc[-1]
    assert last["end_altitude"] == pytest.approx(15 / 0.0003048, abs=5)
    assert last["end_lon"] == pytest.approx(-124.0, abs=0.01)
    assert last["segment_type"] == "descent"
    assert plan.iloc[0]["end_altitude"] == pytest.approx(60_000)
