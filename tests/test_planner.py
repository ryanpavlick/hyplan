"""Tests for the planner's document, edits and files (no browser)."""

import datetime
import gc
import json
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
from pyproj import Geod

import hyplan.planner.edits
import hyplan.planner.files
import hyplan.script
from hyplan.exceptions import HyPlanValueError
from hyplan.lait import to_lait
from hyplan.planner.document import PlannerDocument, match_aircraft
from hyplan.planner.edits import (
    PATTERN_FORMS,
    Edits,
    parse_position,
    pattern_settings,
    read_positions,
)
from hyplan.planner.files import EXPORTS, export, open_file, zipped
from hyplan.script import FlightScript, Place
from hyplan.units import ureg
from hyplan.winds import ConstantWindField

GEOD = Geod(ellps="WGS84")
TAKEOFF = "2027-06-15T16:00:00+00:00"
AIRPORTS = {"KEDW": (34.905, -117.884, 2300), "KPMD": (34.629, -118.085, 2543)}


@pytest.fixture(autouse=True)
def airports(monkeypatch):
    def airport(code):
        if code not in AIRPORTS:
            raise HyPlanValueError(f"no airport {code}")
        lat, lon, feet = AIRPORTS[code]
        return SimpleNamespace(latitude=lat, longitude=lon, elevation=feet * ureg.foot,
                               icao_code=code, name=code)

    def nearest(lat, lon):
        return min(AIRPORTS, key=lambda c: GEOD.inv(lon, lat, AIRPORTS[c][1], AIRPORTS[c][0])[2])

    for module in (hyplan.script, hyplan.planner.edits, hyplan.planner.files):
        monkeypatch.setattr(module, "Airport", airport)
    monkeypatch.setattr(hyplan.planner.files, "find_nearest_airport", nearest)


@pytest.fixture
def doc():
    return PlannerDocument()


@pytest.fixture
def edits(doc):
    return Edits(doc)


@pytest.fixture
def flight(edits):
    """An ER-2 flight with two lines and a waypoint."""
    f = edits.add_flight("High", "NASA_ER2", "KEDW", takeoff_time=TAKEOFF)["flight"]
    edits.add_steps(f, [
        {"do": "line", "from": [36, -119.6], "to": [36, -118.4], "altitude_ft": 60_000, "name": "A"},
        {"do": "line", "from": [36.2, -118.4], "to": [36.2, -119.6]},
        {"do": "waypoint", "at": [35.5, -119.5], "hold_min": 5}])
    return f


def steps(doc, f):
    return doc.flight(f)["steps"]


def nmi(a, b):
    return GEOD.inv(a[1], a[0], b[1], b[0])[2] / 1852


class TestDocument:
    def test_describe(self, doc, flight):
        d = doc.describe_flight(flight)
        assert not d["problem"]
        assert [r["name"] for r in d["rows"]] == [
            "KEDW", "A start", "A end", "Line 2 start", "Line 2 end", "Point 1", "KEDW"]
        minutes = [r["min"] for r in d["rows"]]
        assert minutes == sorted(minutes)
        assert d["rows"][-1]["min"] == pytest.approx(d["total_min"])
        assert d["rows"][-1]["total_nmi"] == pytest.approx(d["total_nmi"], abs=0.02)
        assert sum(r["leg_nmi"] for r in d["rows"]) == pytest.approx(d["total_nmi"], abs=0.1)
        assert d["rows"][2]["course"] == pytest.approx(90, abs=1)
        assert len(d["track"]["lines"]) == 2
        assert d["rows"][1]["min"] == pytest.approx(d["track"]["lines"][0][0], abs=1e-3)
        assert 0 < max(d["sun"]["elevation"]) < 90
        assert d["rows"][1]["sun_elevation"] > d["rows"][0]["sun_elevation"]
        assert [h["ref"] for h in d["handles"]][:2] == ["s:0:from", "s:0:to"]
        json.dumps(d)

    def test_headwind(self, doc, edits, flight):
        edits.set_flight(flight, {"wind": {"kind": "constant", "speed_kt": 50, "from_deg": 90}})
        rows = doc.describe_flight(flight)["rows"]
        assert rows[2]["headwind_kt"] == pytest.approx(50, abs=1)
        assert rows[4]["headwind_kt"] == pytest.approx(-50, abs=1)
        assert rows[2]["ground_kt"] < rows[4]["ground_kt"]

    def test_leg_values_ignore_the_turn_onto_the_next_leg(self, doc, edits):
        f = edits.add_flight("West", "NASA_ER2", "KEDW", takeoff_time=TAKEOFF)["flight"]
        edits.add_steps(f, [{"do": "waypoint", "at": [35, lon], "altitude_ft": 60_000}
                            for lon in (-121, -114)])
        edits.set_flight(f, {"wind": {"kind": "constant", "speed_kt": 50, "from_deg": 90}})
        row = doc.describe_flight(f)["rows"][1]
        assert row["course"] == pytest.approx(265, abs=2)
        assert row["headwind_kt"] == pytest.approx(-50, abs=1)

    def test_course_after_turning_steps(self, doc, edits):
        f = edits.add_flight("T", "NASA_ER2", "36, -120", takeoff_time=TAKEOFF)["flight"]
        edits.add_steps(f, [{"do": "fly", "minutes": 5}, {"do": "turn", "angle": 90}])
        assert doc.describe_flight(f)["rows"][-1]["course"] == pytest.approx(90, abs=0.5)

    def test_undo_covers_a_whole_drag(self, doc, edits, flight):
        original = json.dumps(doc.data)
        for lat in (36.1, 36.2, 36.3):
            doc.edit(lambda lat=lat: edits.move(["s:2:at"], [[lat, -119.5]], flight), done=False)
        doc.edit(lambda: edits.move(["s:2:at"], [[36.4, -119.5]], flight))
        assert steps(doc, flight)[2]["at"][0] == 36.4
        doc.undo()
        assert json.dumps(doc.data) == original
        doc.redo()
        assert steps(doc, flight)[2]["at"][0] == 36.4
        with pytest.raises(HyPlanValueError):
            doc.edit(lambda: edits.move(["s:2:at"], [[99, 0]], flight))
        assert steps(doc, flight)[2]["at"][0] == 36.4

    def test_refused_drop_ends_the_drag(self, doc, edits, flight):
        doc.undo_stack.clear()
        doc.changed = False
        doc.edit(lambda: edits.move(["s:2:at"], [[36.5, -119.5]], flight), done=False)
        with pytest.raises(HyPlanValueError):
            doc.edit(lambda: edits.move(["s:2:at"], [[99, 0]], flight))
        assert (len(doc.undo_stack), doc.changed) == (1, True)
        doc.edit(lambda: edits.add_place("P", "36, -119"))
        assert len(doc.undo_stack) == 2
        doc.undo()
        assert steps(doc, flight)[2]["at"][0] == 36.5
        doc.undo()
        assert steps(doc, flight)[2]["at"][0] == 35.5

    def test_undo_keeps_the_view(self, doc, edits, flight):
        doc.edit(lambda: edits.add_place("P", "36, -119"))
        doc.data["view"] = {"projection": "EPSG:3413"}
        for move in (doc.undo, doc.redo):
            move()
            assert doc.data["view"] == {"projection": "EPSG:3413"}

    def test_replaced_wind_is_planned_again(self, doc, edits, flight):
        edits.set_flight(flight, {"wind": {"kind": "source", "source": "w"}})
        doc.winds["w"] = ConstantWindField(5 * ureg.knot, 90)
        first = doc.flown(flight)
        # The cache goes by id(), so a wind it knows must not make way for another.
        old = weakref.ref(doc.winds["w"])
        doc.winds["w"] = ConstantWindField(60 * ureg.knot, 90)
        gc.collect()
        assert old() is not None
        assert doc.flown(flight).flight.duration != first.flight.duration

    @pytest.mark.parametrize("place", ["P", "\u00cele"])
    def test_only_changed_flights_are_planned_again(self, doc, edits, flight, place):
        edits.add_place(place, "36, -119")
        other = edits.add_flight("Low", "NASA_P3", "KPMD", takeoff_time=TAKEOFF)["flight"]
        edits.add_steps(other, [{"do": "waypoint", "at": place, "altitude_ft": 20_000}])
        first = doc.flown(flight).rev, doc.flown(other).rev
        edits.move([f"p:{place}"], [[36.1, -119]])
        assert doc.flown(flight).rev == first[0]
        assert doc.flown(other).rev != first[1]
        assert doc.flown(other).run.sequence[0].latitude == 36.1

    def test_problem_keeps_the_last_track(self, doc, edits, flight):
        doc.flown(flight)
        edits.set_step(flight, 0, {"altitude_ft": "=level"})
        d = doc.describe_flight(flight)
        assert "step 1" in d["problem"]
        assert d["stale"]
        assert d["track"]
        assert doc.checks()[0]["level"] == "error"
        with pytest.raises(HyPlanValueError, match="High"):
            doc.mission()

    def test_partial_points(self, doc, edits, flight):
        """A flight of only points is also shown up to the problem."""
        doc.flown(flight)
        edits.set_step(flight, 2, {"altitude_ft": "=level"})
        d = doc.describe_flight(flight)
        assert d["problem_step"] == 2
        assert not d["stale"]
        assert len(d["track"]["lines"]) == 2

    def test_partial_maneuvers(self, doc, edits):
        f = edits.add_flight("M", "NASA_ER2", "36, -120", takeoff_time=TAKEOFF)["flight"]
        edits.add_steps(f, [{"do": "fly", "minutes": 10}, {"do": "fly_to", "to": "Nowhere"}])
        d = doc.describe_flight(f)
        assert d["problem_step"] == 1
        assert d["total_min"] == pytest.approx(10, abs=0.1)
        assert [r["name"] for r in d["rows"]] == ["Start", "Fly straight"]

    def test_checks_find_close_approaches(self, doc, edits, flight):
        copy = edits.duplicate_flight(flight)["flight"]
        assert any("come within" in c["text"] for c in doc.checks())
        edits.set_flight(copy, {"takeoff_time": "2027-06-16T16:00"})
        assert not any("come within" in c["text"] for c in doc.checks())

    @pytest.mark.parametrize("text, name", [
        ("ER2 flight 1", "NASA_ER2"), ("P-3 low", "NASA_P3"), ("WP-3D", "NOAA_WP3D"), ("x", None),
        ("September 2", None), ("River 2", None), ("Loop 3", None), ("Group 3", None),
        ("ER 2", "NASA_ER2"), ("high_ER2_1", "NASA_ER2"), ("P-3B", "NASA_P3"),
        ("P-3 Orion (WP-3D) x", "NOAA_WP3D"), ("G-III", "NASA_GIII"), ("C-130H", "NASA_C130"),
        ("Gulfstream V Loop 3", "NASA_GV"), ("Gulfstream IV", "NASA_GIV"),
        ("Gulfstream IV-SP", "NOAA_GIV"), ("Gulfstream G550", "DLR_HALO"),
        ("King Air 200", "KingAirB200"), ("King Air B200", "KingAirB200")])
    def test_match_aircraft(self, text, name):
        assert match_aircraft(text) == name


class TestEdits:
    def test_add_goes_before_landing(self, doc, edits, flight):
        edits.add_steps(flight, [{"do": "land"}])
        got = edits.add_steps(flight, [{"do": "waypoint", "at": [35, -119]}])
        assert got["select"] == ["s:3:at"]
        assert steps(doc, flight)[-1]["do"] == "land"
        assert steps(doc, flight)[3]["altitude_ft"] == 60_000

    def test_delete_reorder_duplicate(self, doc, edits, flight):
        edits.add_steps(flight, [
            {"do": "repeat", "times": 2}, {"do": "fly", "minutes": 1}, {"do": "end_repeat"}])
        edits.reorder(flight, [3], 0)
        assert [s["do"] for s in steps(doc, flight)][:4] == ["repeat", "fly", "end_repeat", "line"]
        edits.duplicate(flight, [0])
        assert [s["do"] for s in steps(doc, flight)].count("repeat") == 2
        edits.delete(flight, steps=[5])
        assert [s["do"] for s in steps(doc, flight)].count("end_repeat") == 1
        edits.delete(flight, refs=["s:3:from", "s:3:to"])
        assert [s["do"] for s in steps(doc, flight)][3:] == ["line", "waypoint"]

    def test_wrap(self, doc, edits, flight):
        edits.wrap(flight, [0, 1], "repeat", {"times": "3"})
        assert [s["do"] for s in steps(doc, flight)] == [
            "repeat", "line", "line", "end_repeat", "waypoint"]
        assert not doc.describe_flight(flight)["problem"]
        assert doc.describe_flight(flight)["rows"][1]["times"] == 3

    def test_reverse(self, doc, edits, flight):
        edits.reverse(flight, [0, 1])
        assert steps(doc, flight)[0]["from"] == [36.2, -119.6]
        assert steps(doc, flight)[1]["to"] == [36, -119.6]
        edits.reverse(flight, [0])
        assert steps(doc, flight)[0]["from"] == [36.2, -118.4]

    def test_shift_rotate(self, doc, edits, flight):
        refs = ["s:0:from", "s:0:to"]
        edits.shift(refs, 10, 0, flight)
        assert nmi(steps(doc, flight)[0]["from"], (36, -119.6)) == pytest.approx(10, abs=1e-3)
        before = nmi(steps(doc, flight)[0]["from"], steps(doc, flight)[0]["to"])
        edits.rotate(refs, 90, None, flight)
        a, b = steps(doc, flight)[0]["from"], steps(doc, flight)[0]["to"]
        assert nmi(a, b) == pytest.approx(before, abs=0.05)
        assert a[1] == pytest.approx(b[1], abs=0.02)
        assert a[0] > b[0]  # west end, turned clockwise, is now the north end

    def test_snap(self, doc, edits, flight):
        low = edits.add_flight("Low", "NASA_P3", "KPMD", takeoff_time=TAKEOFF)["flight"]
        edits.add_steps(low, [{"do": "waypoint", "at": [36.05, -119], "altitude_ft": 20_000}])
        edits.snap(["s:0:at"], low)
        assert steps(doc, low)[0]["at"][0] == pytest.approx(36.003, abs=0.01)

    def test_add_by_distance(self, doc, edits, flight):
        edits.add_by_distance(flight, 90, distance_nmi=30)
        at = steps(doc, flight)[3]["at"]
        assert nmi(at, (35.5, -119.5)) == pytest.approx(30, abs=1e-3)
        edits.add_by_distance(flight, 0, minutes=10, reference="sun")
        row = doc.describe_flight(flight)["rows"][-3]
        new = steps(doc, flight)[4]["at"]
        bearing = GEOD.inv(at[1], at[0], new[1], new[0])[0] % 360
        assert bearing == pytest.approx(row["sun_azimuth"], abs=3)
        edits.add_by_distance(flight, 90, distance_nmi=5, reference="track", after=0)
        new = steps(doc, flight)[1]["at"]
        assert GEOD.inv(-118.4, 36, new[1], new[0])[0] % 360 == pytest.approx(180, abs=1)
        with pytest.raises(HyPlanValueError, match="distance or a time"):
            edits.add_by_distance(flight, 90)

    @pytest.mark.parametrize("kind", PATTERN_FORMS)
    def test_patterns(self, doc, edits, flight, kind):
        settings = {"altitude_min_m": 20_000, "altitude_max_m": 30_000,
                    "altitude_start_m": 20_000, "altitude_end_m": 30_000}
        edits.add_pattern(flight, kind, [36.5, -119], settings)
        d = doc.describe_flight(flight)
        assert not d["problem"]
        row = d["rows"][-2]
        assert row["lat"] == pytest.approx(36.5)
        assert row["min"] is not None
        edits.move([row["ref"]], [[37, -119]], flight)
        params = steps(doc, flight)[3]["pattern"]["params"]
        shown = pattern_settings(kind, params)
        key = "radius_m" if "radius_m" in shown else "leg_length_m"
        if key in shown:
            edits.set_pattern(flight, 3, {**shown, key: 12})
            new = steps(doc, flight)[3]["pattern"]["params"]
            assert new[key] == pytest.approx(12 * 1852)
            assert new["center_lat"] == pytest.approx(37, abs=1e-5)
        edits.explode(flight, 3)
        assert steps(doc, flight)[3]["do"] in ("line", "waypoint")
        assert not doc.describe_flight(flight)["problem"]

    def test_moving_lines_pattern(self, doc, edits, flight):
        text = "%length, angle=90\nangle,length,7000\nangle+90,length/2,,BX\nPP,10@0"
        edits.add_moving_lines_pattern(
            flight, text, "L.flt", {"length": "20"}, metric_distance=False)
        new = steps(doc, flight)[3:]
        assert nmi(new[0]["at"], (35.5, -119.5)) == pytest.approx(20, abs=1e-3)
        assert new[1]["name"] == "BX"
        assert [s["altitude_ft"] for s in new] == [7000] * 3
        assert nmi(new[2]["at"], (35.5, -119.5)) == pytest.approx(10, abs=1e-3)
        with pytest.raises(HyPlanValueError, match="value for length"):
            edits.add_moving_lines_pattern(flight, text, "L.flt", {})

    def test_paste_rows(self, doc, edits, flight):
        edits.paste_rows(flight, "name,lat,lon,alt\nX1,35,-119,55000\nX2,35.5,-119")
        assert steps(doc, flight)[3:] == [
            {"do": "waypoint", "at": [35, -119], "name": "X1", "altitude_ft": 55_000},
            {"do": "waypoint", "at": [35.5, -119], "name": "X2", "altitude_ft": 55_000}]

    def test_set_step(self, doc, edits, flight):
        edits.set_step(flight, 2, {"at": "35 30 N, 120 00 W", "altitude_ft": "55,000", "hold_min": ""})
        assert steps(doc, flight)[2] == {
            "do": "waypoint", "at": [35.5, -120], "altitude_ft": 55_000}
        edits.set_step(flight, 2, {"altitude_ft": "level*2"})
        assert steps(doc, flight)[2]["altitude_ft"] == "=level*2"
        with pytest.raises(HyPlanValueError, match="not a number"):
            edits.set_step(flight, 2, {"altitude_ft": "5..5"})

    def test_flights(self, doc, edits, flight):
        low = edits.add_flight("Low", "NASA_P3", "KPMD", takeoff_time=TAKEOFF)["flight"]
        edits.add_steps(low, [
            {"do": "waypoint", "at": at, "altitude_ft": 20_000} for at in ([36, -119.5], [36, -118.5])])
        edits.meet(low, flight, "36, -119", lag_min=5)
        m = doc.mission()
        late = (m.time_at("Low", (36, -119)) - m.time_at("High", (36, -119))).total_seconds()
        assert late == pytest.approx(300, abs=5)
        edits.arrive(low, "36, -119", "2027-06-15T20:00")
        assert doc.mission().time_at("Low", (36, -119)).hour in (19, 20)
        with pytest.raises(HyPlanValueError, match="already a flight"):
            edits.set_flight(low, {"name": "high"})
        edits.order_flights([low, flight])
        assert [f["name"] for f in doc.flights] == ["Low", "High"]
        edits.remove_flight(low)
        assert len(doc.flights) == 1

    def test_versions_and_macros(self, doc, edits, flight):
        edits.save_version(flight, "first")
        edits.save_macro("leg", flight, [0])
        edits.delete(flight, steps=[0, 1])
        edits.insert_macro(flight, "leg")
        assert [s["do"] for s in steps(doc, flight)] == ["waypoint", "line"]
        edits.restore_version(flight, doc.flight(flight)["versions"][0]["id"])
        assert len(steps(doc, flight)) == 3

    def test_annotations(self, doc, edits, flight):
        got = edits.add_annotation("dropsonde", [[36.02, -119]], flight=flight)
        mark = doc.data["annotations"][0]
        assert mark["name"] == "DS01"
        assert mark["points"][0][0] == pytest.approx(36.003, abs=0.005)  # on the track
        edits.move(got["select"], [[37, -119]])
        assert mark["points"] == [[37, -119]]
        area = edits.add_annotation("area", [[1, 1], [1, 2], [2, 2], [2, 1]])["select"]
        edits.delete(refs=area[:1])
        assert len(doc.data["annotations"][1]["points"]) == 3
        edits.delete(refs=area[:1])
        assert len(doc.data["annotations"]) == 1


class TestSurvey:
    AREA = ((36, -119), (36, -118), (36.5, -118), (36.5, -119))

    def box(self, edits, flight, area=None, **settings):
        return edits.add_box(flight, area or self.AREA, **{
            "altitude_ft": 20_000, "spacing_nmi": 5, "heading": 90, **settings})["box"]

    def lines(self, doc, flight, box):
        return [s for s in steps(doc, flight) if s.get("box") == box]

    def test_box_is_redrawn(self, doc, edits, flight):
        box = self.box(edits, flight)
        assert len(self.lines(doc, flight, box)) in (6, 7)
        edits.set_box(box, {"spacing_nmi": 10})
        assert len(self.lines(doc, flight, box)) in (3, 4)
        edits.add_steps(flight, [{"do": "waypoint", "at": [37, -118]}])
        edits.move([f"b:{box}:2", f"b:{box}:3"], [[37, -118], [37, -119]])
        assert len(self.lines(doc, flight, box)) in (6, 7)
        assert steps(doc, flight)[-1]["do"] == "waypoint"  # the box keeps its place
        assert not doc.describe_flight(flight)["problem"]
        edits.rotate([f"b:{box}:{i}" for i in range(4)], 90)
        first = self.lines(doc, flight, box)[0]
        assert abs(first["from"][1] - first["to"][1]) < 0.1
        edits.delete(refs=[f"b:{box}:0"])
        assert len(edits.box(box)["area"]) == 3
        edits.delete_box(box, lines=False)
        assert sum(s["do"] == "line" for s in steps(doc, flight)) > 2
        assert not any("box" in s for s in steps(doc, flight))

    def test_box_settings(self, doc, edits, flight):
        box = edits.add_box(flight, center="36, -119", length_nmi=60, width_nmi=20, heading=45,
                            sensor="AVIRIS-3", altitude_ft=20_000, overlap=30)["box"]
        line = self.lines(doc, flight, box)[0]
        assert GEOD.inv(*line["from"][::-1], *line["to"][::-1])[0] % 180 == pytest.approx(45, abs=1)
        assert nmi(line["from"], line["to"]) == pytest.approx(60, abs=3)
        report = edits.box_report(box)
        assert report["covered"] > 98
        many = report["lines"]
        edits.set_box(box, {"pixel_m": 10})
        assert edits.box_report(box)["lines"] < many
        edits.set_box(box, {"heading": "sun"})
        edits.set_box(box, {"heading": "long"})
        for bad in ({"sensor": None, "pixel_m": None}, {"heading": "x"}, {"sides": 3}):
            with pytest.raises(HyPlanValueError):
                doc.edit(lambda bad=bad: edits.set_box(box, bad))
        with pytest.raises(HyPlanValueError, match="cross"):
            self.box(edits, flight, [[0, 0], [1, 1], [0, 1], [1, 0]])

    def test_box_over_the_date_line(self, doc, edits, flight):
        box = self.box(edits, flight, [[36, 179.5], [36, -179.5], [36.5, -179.5], [36.5, 179.5]])
        for line in self.lines(doc, flight, box):
            assert nmi(line["from"], line["to"]) == pytest.approx(48.5, abs=2.5)

    def test_best_heading(self, doc, edits, flight):
        edits.delete(flight, steps=[0, 1, 2])
        box = self.box(edits, flight, heading=0)
        before = doc.describe_flight(flight)["total_min"]
        got = edits.best_heading(box, 45)
        assert "fastest heading" in got["message"]
        assert doc.describe_flight(flight)["total_min"] <= before

    @pytest.mark.parametrize("method", ["best", "quick"])
    def test_optimize(self, doc, edits, flight, method):
        edits.delete(flight, steps=[0, 1, 2])
        at = [36.0, 36.8, 36.2, 36.6, 36.4]
        edits.add_steps(flight, [
            {"do": "line", "from": [a, -119], "to": [a, -118], "altitude_ft": 60_000, "name": str(a)}
            for a in at])
        before = doc.describe_flight(flight)["total_min"]
        got = edits.optimize(flight, method=method, seconds=1)
        after = doc.describe_flight(flight)["total_min"]
        assert "shorter" in got["message"]
        assert after < before - 5
        mine = steps(doc, flight)
        assert sorted(s["name"] for s in mine) == sorted(map(str, at))
        assert all(s["from"][0] == float(s["name"]) for s in mine)
        assert len({s["from"][1] for s in mine}) == 2  # some are flown the other way
        assert "nothing changed" in edits.optimize(flight, method="quick")["message"]

    def test_split_over_flights(self, doc, edits, flight):
        edits.delete(flight, steps=[0, 1, 2])
        box = self.box(edits, flight, altitude_ft=60_000, spacing_nmi=3)
        number = len(self.lines(doc, flight, box))
        got = edits.optimize(flight, method="quick", split=True, max_hours=3, per_day_hours=3)
        assert len(got["flights"]) > 1
        assert sum(len(f["steps"]) for f in doc.flights) == number
        assert len({f["takeoff_time"][:10] for f in doc.flights}) == len(doc.flights)
        for f in doc.flights:
            assert doc.describe_flight(f["id"])["total_min"] < 200

    def test_line_tools(self, doc, edits, flight):
        edits.change_lines(flight, [0], "lengthen", start_nmi=5, end_nmi=-2)
        line = steps(doc, flight)[0]
        assert nmi(line["from"], line["to"]) == pytest.approx(58.42 + 3, abs=0.05)
        edits.change_lines(flight, [0], "sideways", distance_nmi=10)
        assert steps(doc, flight)[0]["from"][0] == pytest.approx(36 - 1 / 6, abs=0.01)
        edits.change_lines(flight, [0], "turn", angle=90)
        assert abs(steps(doc, flight)[0]["from"][1] - steps(doc, flight)[0]["to"][1]) < 0.02
        got = edits.change_lines(flight, [1], "copies", count=2, spacing_nmi=5)
        assert got["steps"] == [1, 2, 3]
        edits.change_lines(flight, [1], "split", max_nmi=20)
        assert len(steps(doc, flight)) > 6
        area = edits.add_annotation("area", [[35, -119.2], [35, -118.8], [37, -118.8], [37, -119.2]])
        lines = [i for i, s in enumerate(steps(doc, flight)) if s["do"] == "line"]
        edits.change_lines(flight, lines, "clip", area=area["annotation"])
        for s in steps(doc, flight):
            if s["do"] == "line":
                assert -119.21 < min(s["from"][1], s["to"][1]) < -118.79
        assert not doc.describe_flight(flight)["problem"]

    def test_add_line_and_report(self, doc, edits, flight):
        edits.add_line(flight, "36, -119", 40, 90, toward_sun=True, name="Across")
        edits.set_flight(flight, {"sensor": "AVIRIS-3"})
        row = edits.line_report(flight)[-1]
        assert row["name"] == "Across"
        assert row["nmi"] == pytest.approx(40)
        assert row["sun_angle"] > 60
        assert row["swath_nmi"] > 1
        assert 0 <= row["glint"] <= 100

    def test_coordinated_line(self, doc, edits, flight):
        low = edits.add_flight("Low", "NASA_P3", "KPMD", takeoff_time=TAKEOFF, altitude_ft=20_000)
        edits.add_coordinated_line(flight, low["flight"], "36.8, -119", 0, 60)
        m = doc.mission()
        late = (m.time_at("Low", (36.8, -119)) - m.time_at("High", (36.8, -119))).total_seconds()
        assert abs(late) < 5


class TestPlaces:
    def test_linked_and_renamed(self, doc, edits, flight):
        edits.add_place("A", "36, -119")
        edits.add_place("B", formula="offset(A, 60, 90)")
        edits.add_steps(flight, [{"do": "waypoint", "at": "B"}, {"do": "fly_to", "to": "=between(A, B, 0.5)"}])
        edits.set_place("A", {"name": "Center"})
        assert doc.data["places"]["B"]["formula"] == "offset(Center, 60, 90)"
        assert steps(doc, flight)[4]["to"] == "=between(Center, B, 0.5)"
        edits.move(["p:Center"], [[37, -119]])
        assert doc.positions()["B"][0] == pytest.approx(37, abs=0.02)
        with pytest.raises(HyPlanValueError, match="defined from"):
            doc.edit(lambda: edits.move(["p:B"], [[1, 1]]))
        with pytest.raises(HyPlanValueError, match="defined from"):
            doc.edit(lambda: edits.delete_places(["Center"]))
        with pytest.raises(HyPlanValueError, match="uses B"):
            doc.edit(lambda: edits.delete_places(["B"]))
        with pytest.raises(HyPlanValueError, match="circle"):
            doc.edit(lambda: edits.set_place("Center", {"formula": "offset(B, 1, 1)"}))
        for bad in ("2x", "a b", "here", "B"):
            with pytest.raises(HyPlanValueError):
                edits.add_place(bad, "1, 1")

    def test_generate(self, doc, edits, flight):
        edits.add_place("A", "36, -119")
        edits.add_place("B", "37, -119")
        edits.places_on_line("A", "B", "L", interval_nmi=20)
        assert [n for n in doc.data["places"] if n[0] == "L"] == ["L01", "L02", "L03"]
        edits.places_on_line("A", "B", "M", count=3)
        assert doc.positions()["M02"][0] == pytest.approx(36.5, abs=1e-3)
        edits.places_on_circle("A", 30, 4, "C", first_bearing=45)
        assert nmi(doc.positions()["C03"], (36, -119)) == pytest.approx(30, abs=1e-3)
        edits.places_from_text("10 20 one\n10 21 two", first_at="A")
        assert doc.positions()["one"] == pytest.approx((36, -119))
        assert nmi(doc.positions()["two"], (36, -119)) == pytest.approx(nmi((10, 20), (10, 21)), abs=0.01)
        edits.places_from_flight(flight)
        assert sum(n[0] == "K" for n in doc.data["places"]) >= 5

    @pytest.mark.parametrize("text, where", [
        ("36.5, -119.25", (36.5, -119.25)), ("36.5 -119.25", (36.5, -119.25)),
        ("36 30 N 119 15 W", (36.5, -119.25)), ("N36 30.0 W119 15.0", (36.5, -119.25)),
        ("36°30'00\"N, 119°15'00\"W", (36.5, -119.25)), ("36.5, 240.75", (36.5, -119.25)),
        ("abc", None), ("95, 10", None), ("5", None)])
    def test_positions(self, text, where):
        got = parse_position(text)
        assert got == (pytest.approx(where) if where else None)

    def test_read_positions(self):
        text = "# list\nWFF,37.9,-75.4,^c\n10\t20\tBuoy 1\n"
        assert [(n, w) for n, w, _ in read_positions(text)] == [
            ("WFF", (37.9, -75.4)), ("Buoy 1", (10, 20))]
        with pytest.raises(HyPlanValueError, match="Row 2"):
            read_positions("1,2\nx,y")


class TestFiles:
    def test_planner_file(self, tmp_path, doc, edits, flight):
        edits.add_place("A", "36, -119")
        doc.save(tmp_path / "x.json")
        new = PlannerDocument()
        open_file(new, "x.json", (tmp_path / "x.json").read_bytes())
        assert new.data == doc.data
        assert not doc.changed

    def test_script_files_share_places(self, tmp_path, doc, edits):
        edits.add_place("A", "1, 1")
        script = FlightScript("S", [{"do": "fly_to", "to": "A"}], {"A": Place(36, -119)})
        script.save(tmp_path / "s.json")
        open_file(doc, "s.json", (tmp_path / "s.json").read_bytes())
        assert doc.data["places"]["A_2"]["latitude"] == 36
        assert doc.flights[0]["steps"][0]["to"] == "A_2"

    def test_three_files_with_the_same_place(self, tmp_path, doc):
        for lat in (36, 37, 38):
            FlightScript("S", [{"do": "fly_to", "to": "A"}], {"A": Place(lat, -119)}).save(
                tmp_path / "s.json")
            open_file(doc, "s.json", (tmp_path / "s.json").read_bytes())
        assert [doc.data["places"][f["steps"][0]["to"]]["latitude"] for f in doc.flights] == [
            36, 37, 38]

    @pytest.mark.parametrize("mine", ["A", "a"])
    def test_renamed_places_keep_their_links(self, doc, edits, mine):
        edits.add_place(mine, "1, 1")
        edits.add_place("B", formula=f"offset({mine}, 60, 90)")
        point = {"do": "waypoint", "altitude_ft": 20_000}
        flight = doc.add_flight(FlightScript(
            "S", [{**point, "at": "A"}, {**point, "at": "B"}],
            {"A": Place(36, -119), "B": Place(formula=f"offset({mine}, 60, 90)"),
             "A_2": Place(5, 5)},
            takeoff_time=datetime.datetime(2027, 6, 15, 16)), "NASA_P3")
        flown = doc.flown(flight["id"])
        assert not flown.problem
        a, b = flown.run.sequence
        assert (a.latitude, a.longitude) == (36, -119)
        assert nmi((a.latitude, a.longitude), (b.latitude, b.longitude)) == pytest.approx(60)
        assert doc.positions()[mine] == (1, 1)
        assert doc.positions()["A_2"] == (5, 5)

    def test_places_that_differ_in_capitals(self, doc, edits):
        edits.add_place("A", "1, 1")
        flight = doc.add_flight(FlightScript(
            "S", [{"do": "fly_to", "to": "A"}, {"do": "fly_to", "to": "=offset(a, 1, 1)"}],
            {"A": Place(36, -119), "a": Place(37, -119)}), "NASA_P3")
        first, second = (s["to"] for s in flight["steps"])
        places = doc.data["places"]
        assert places[first]["latitude"] == 36
        assert places[second[len("=offset("):].split(",")[0]]["latitude"] == 37

    def test_macro_brings_its_places(self, tmp_path, doc, edits):
        edits.add_place("A", "1, 1")
        f = edits.add_flight("M", "NASA_ER2", "36, -120", takeoff_time=TAKEOFF)["flight"]
        script = FlightScript("mm", [{"do": "fly_to", "to": "A"}], {"A": Place(36, -119)})
        to_lait(script, tmp_path / "mm.mflt", "ER-2")
        data = (tmp_path / "mm.mflt").read_bytes()
        assert open_file(doc, "mm.mflt", data)["macro"] == "mm"
        assert open_file(doc, "mm.mflt", data)["macro"] == "mm 2"
        edits.insert_macro(f, "mm")
        flown = doc.flown(f)
        assert not flown.problem
        assert flown.run.marks[-1].latitude == pytest.approx(36, abs=1e-3)
        assert flown.run.marks[-1].longitude == pytest.approx(-119, abs=1e-3)

    def test_moving_lines_keeps_the_aircraft(self, doc, edits):
        pytest.importorskip("openpyxl")
        for name, aircraft in (("Loop 3", "NCAR_GV"), ("September 2", "NASA_P3")):
            f = edits.add_flight(name, aircraft, "KEDW", takeoff_time=TAKEOFF)["flight"]
            edits.add_steps(f, [{"do": "waypoint", "at": [36, -119], "altitude_ft": 20_000}])
        (name, data), = export(doc, ["moving_lines"]).items()
        new = PlannerDocument()
        open_file(new, name, data, "NCAR_GV")
        assert [f["aircraft"] for f in new.flights] == ["NCAR_GV", "NASA_P3"]

    def test_moving_lines_start_on_a_line(self, doc, edits):
        pytest.importorskip("openpyxl")
        f = edits.add_flight("High", "NASA_ER2", "", takeoff_time=TAKEOFF)["flight"]
        edits.add_steps(f, [
            {"do": "line", "from": [36, -119.6], "to": [36, -118.4], "altitude_ft": 60_000},
            {"do": "waypoint", "at": [36.5, -119], "altitude_ft": 60_000}])
        (name, data), = export(doc, ["moving_lines"]).items()
        new = PlannerDocument()
        open_file(new, name, data)
        line, point = new.flights[0]["steps"]
        assert (line["do"], "name" in point) == ("line", False)
        old, back = (d.describe_flight(d.flights[0]["id"]) for d in (doc, new))
        assert back["total_min"] == pytest.approx(old["total_min"], abs=0.1)

    def test_moving_lines(self, tmp_path, doc, edits, flight):
        pytest.importorskip("openpyxl")
        edits.add_annotation("dropsonde", [[36, -119]], name="DS7", flight=flight)
        edits.add_annotation("area", [[1, 1], [1, 2], [2, 2]])
        files = export(doc, ["moving_lines"])
        (name, data), = files.items()
        assert name.endswith("_moving_lines.xlsx")
        new = PlannerDocument()
        open_file(new, name, data)
        flight2 = new.flights[0]
        assert flight2["aircraft"] == "NASA_ER2"
        assert (flight2["start"], flight2["finish"]) == ("KEDW", "KEDW")
        assert new.flown(flight2["id"]).problem == ""
        old, back = (d.describe_flight(d.flights[0]["id"]) for d in (doc, new))
        assert back["total_nmi"] == pytest.approx(old["total_nmi"], rel=0.05)
        assert [s["do"] for s in flight2["steps"]] == ["line", "line", "waypoint"]
        assert nmi(flight2["steps"][0]["from"], (36, -119.6)) < 0.05
        assert nmi(flight2["steps"][1]["to"], (36.2, -119.6)) < 0.05
        marks = new.data["annotations"]
        assert [(m["kind"], m["name"], len(m["points"])) for m in marks] == [
            ("dropsonde", "DS7", 1), ("area", "pg01", 3)]
        assert marks[0]["flight"] == flight2["id"]

    def test_goddard(self, doc, edits, flight):
        edits.add_place("A", "36, -119")
        f = edits.add_flight("G", "NASA_ER2", "36, -120", takeoff_time=TAKEOFF)["flight"]
        edits.add_steps(f, [{"do": "fly_to", "to": "A"}, {"do": "repeat", "times": 2},
                            {"do": "turn", "angle": 90}, {"do": "end_repeat"}])
        (name, data), = export(doc, ["goddard"], [f]).items()
        assert name == "G.flt"
        new = PlannerDocument()
        open_file(new, name, data)
        assert [s["do"] for s in new.flights[0]["steps"]][:2] == ["fly_to", "for"] or \
            "turn" in [s["do"] for s in new.flights[0]["steps"]]
        assert np.isclose(new.describe_flight(new.flights[0]["id"])["total_min"],
                          doc.describe_flight(f)["total_min"], atol=0.2)

    def test_goddard_keeps_flight_names(self, doc, edits):
        doc.data["name"] = "Campaign X"
        new = PlannerDocument()
        for name in ("One", "Two"):
            f = edits.add_flight(name, "NASA_ER2", "36, -120", takeoff_time=TAKEOFF)["flight"]
            edits.add_steps(f, [{"do": "fly", "minutes": 10}])
        # His planner has no flight lines, so this one is written as its track.
        edits.add_steps(f, [{"do": "line", "from": [37, -120], "to": [37, -119],
                             "altitude_ft": 60_000}])
        for name, data in export(doc, ["goddard"]).items():
            open_file(new, name, data)
        assert [f["name"] for f in new.flights] == ["One", "Two"]

    def test_similar_names_get_their_own_files(self, doc, edits):
        names = ("Leg 1", "Leg/1", "leg_1", "Leg-1")
        for name in names:
            f = edits.add_flight(name, "NASA_ER2", "KEDW", takeoff_time=TAKEOFF)["flight"]
            edits.add_steps(f, [{"do": "waypoint", "at": [36, -119], "altitude_ft": 50_000}])
        files = export(doc, ["gpx", "foreflight"])
        assert {n for n in files if n.endswith(".gpx")} == {
            "Leg_1_gpx.gpx", "Leg_1_2_gpx.gpx", "leg_1_3_gpx.gpx", "Leg-1_gpx.gpx"}
        assert len(files) == 3 * len(names)
        with pytest.raises(HyPlanValueError, match="Choose a flight"):
            export(doc, ["gpx"], [])

    def test_kml_has_every_waypoint(self, doc, edits):
        edits.add_place("A", "36, -119")
        f = edits.add_flight("K", "NASA_ER2", "KEDW", takeoff_time=TAKEOFF)["flight"]
        edits.add_steps(f, [
            *({"do": "waypoint", "at": at, "altitude_ft": "=20000*2"}
              for at in ("A", "=offset(A, 60, 90)", "KPMD", "36.5, -119")),
            {"do": "line", "from": "=offset(A, 60, 0)", "to": "=offset(A, 90, 0)",
             "altitude_ft": "=20000*2"}])
        rows = doc.describe_flight(f)["rows"]
        assert nmi((rows[2]["lat"], rows[2]["lon"]), (36, -119)) == pytest.approx(60, abs=0.01)
        assert (rows[3]["lat"], rows[3]["lon"]) == AIRPORTS["KPMD"][:2]
        assert rows[2]["ref"] is None
        assert "lat" not in rows[2]["edit"]
        kml = export(doc, ["kml"])["Untitled.kml"].decode()
        points = kml[kml.index("<name>Waypoints"):kml.index("<name>Places")]
        heights = [float(c.split("<")[0].split(",")[2])
                   for c in points.split("<coordinates>")[1:]]
        assert len(heights) == 8
        assert heights[1:-1] == pytest.approx([40_000 * 0.3048] * 6, abs=1)

    def test_line_ends_that_depend_on_the_flight(self, doc, edits):
        f = edits.add_flight("K", "NASA_ER2", "36, -120", takeoff_time=TAKEOFF)["flight"]
        edits.add_steps(f, [
            {"do": "set", "variable": "GAP", "value": 30},
            {"do": "fly", "minutes": 5},
            {"do": "line", "from": "=offset(point(36, -119), GAP, 0)", "to": [37, -119],
             "altitude_ft": 60_000}])
        row = doc.describe_flight(f)["rows"][-2]
        assert nmi((row["lat"], row["lon"]), (36, -119)) == pytest.approx(30, abs=0.01)

    def test_row_times_in_a_flight_with_maneuvers(self, doc, edits):
        """Points have the time they are reached, not when the way there began."""
        f = edits.add_flight("K", "NASA_ER2", "KEDW", takeoff_time=TAKEOFF)["flight"]
        plain = [{"do": "waypoint", "at": [36, -119], "altitude_ft": 50_000, "hold_min": 10},
                 {"do": "line", "from": [37, -119], "to": [37, -120], "altitude_ft": 50_000}]
        edits.add_steps(f, [*plain, {"do": "fly", "minutes": 5}])
        _, point, start, end, *_ = doc.describe_flight(f)["rows"]
        plan = doc.flown(f).plan
        ends = plan["time_to_segment"].cumsum()
        hold, line = ((plan["segment_type"] == kind).to_numpy() for kind in ("loiter", "flight_line"))
        assert point["min"] == pytest.approx(ends[hold].iloc[0] - 10)
        assert end["min"] == pytest.approx(ends[line].iloc[0])
        assert end["min"] - start["min"] == pytest.approx(plan["time_to_segment"][line].iloc[0])
        assert start["min"] > point["min"] + 10

    def test_names_the_flight_changes(self, doc, edits):
        edits.add_place("A", "36, -119")
        f = edits.add_flight("K", "NASA_ER2", "36, -120", takeoff_time=TAKEOFF)["flight"]
        point = {"do": "waypoint", "altitude_ft": 60_000}
        edits.add_steps(f, [
            {**point, "at": "A"}, {"do": "set_place", "place": "a", "at": [38, -119]},
            {**point, "at": "A"}, {**point, "at": "=offset(A, 60, 0)"},
            {"do": "line", "from": "=offset(A, 90, 0)", "to": "=offset(A, 120, 0)",
             "altitude_ft": 60_000}])
        rows = doc.describe_flight(f)["rows"][1:]
        assert (rows[0]["lat"], rows[0]["ref"]) == (36, "p:A")
        assert (rows[1]["lat"], rows[1]["ref"]) == (pytest.approx(38), None)
        assert [nmi((38, -119), (r["lat"], r["lon"])) for r in rows[2:]] == pytest.approx(
            [60, 90, 120], abs=0.1)

    def test_kml_over_the_date_line(self, doc, edits):
        f = edits.add_flight("D", "NASA_ER2", "10, 179", takeoff_time=TAKEOFF)["flight"]
        edits.add_steps(f, [{"do": "waypoint", "at": [10, -179], "altitude_ft": 60_000}])
        kml = export(doc, ["kml"])["Untitled.kml"].decode()
        lons = [float(c.split(">")[1].split()[0]) for c in kml.split("<gx:coord")[1:]]
        assert min(lons) < -179
        assert max(lons) > 179
        assert all(abs(lon) <= 180 for lon in lons)

    def test_pattern_file_asks_for_values(self, doc):
        got = open_file(doc, "p.flt", b"%length, angle=0\nangle, length")
        assert got["pattern"]["variables"] == {"length": None, "angle": 0.0}

    def test_every_export(self, doc, edits, flight):
        for module in ("pptx", "docx", "openpyxl"):
            pytest.importorskip(module)
        edits.add_place("A", "36, -119")
        edits.add_annotation("area", [[1, 1], [1, 2], [2, 2]])
        edits.set_flight(flight, {"sensor": "AVIRIS-3"})
        files = export(doc, list(EXPORTS), options={"sections": ["summary", "map", "coverage"]})
        assert len(files) >= len(EXPORTS)
        assert all(files.values())
        kml = next(v for k, v in files.items() if k.endswith(".kml")).decode()
        for text in ("High track", "A start", "Places", "Area 1", "gx:Track"):
            assert text in kml
        assert zipped(files)[:2] == b"PK"

    def test_wrong_files(self, doc):
        for name, data in (("a.json", b"{}"), ("a.doc", b""), ("a.flt", b"hello")):
            with pytest.raises(HyPlanValueError):
                open_file(doc, name, data)


    @pytest.mark.parametrize("where, value", [
        (("flights", 0, "name"), None), (("flights", 0), "x"), (("flights", 0, "steps", 0), "x"),
        (("flights", 0, "steps"), None), (("flights", 0, "steps", 0), {"do": "pattern"}),
        (("flights", 0, "wind"), None), (("flights", 0, "start"), {"latitude": 1}),
        (("flights", 0, "versions"), [1]), (("places",), None), (("places", "A"), {}),
        (("layers",), [{"id": "x", "kind": "land", "name": "L"}]), (("macros",), {"m": "x"}),
        (("annotations",), [{"id": "x", "name": "M", "kind": "point", "points": None}]),
        (("view",), None)])
    def test_damaged_plans_are_refused(self, doc, edits, flight, where, value):
        edits.add_place("A", "36, -119")
        data = json.loads(json.dumps(doc.data))
        inside = data
        for key in where[:-1]:
            inside = inside[key]
        inside[where[-1]] = value
        before = json.dumps(doc.data)
        with pytest.raises(HyPlanValueError, match="damaged"):
            doc.edit(lambda: open_file(doc, "x.json", json.dumps(data).encode()))
        assert json.dumps(doc.data) == before
        assert not doc.flown(flight).problem

    @pytest.mark.parametrize("change", [
        {"steps": ["x"]}, {"steps": 5}, {"places": {"A": 1}}, {"start": {"latitude": 1}},
        {"takeoff_time": "noon"}, {"takeoff_time": 5}, {"steps": [{"do": "pattern"}]},
        {"places": {"A": {"formula": "offset(B, 1, 1)"}}}])
    def test_damaged_scripts_are_refused(self, doc, change):
        data = {"format": "hyplan-script", "name": "S", "steps": [], "places": {}, **change}
        with pytest.raises(HyPlanValueError):
            doc.edit(lambda: open_file(doc, "s.json", json.dumps(data).encode()))
        assert not doc.flights

    def test_deeply_nested_formula(self, doc, edits, flight):
        steps(doc, flight)[2]["altitude_ft"] = "=" + "-" * 5000 + "1"
        assert "step 3" in doc.describe_flight(flight)["problem"]
        with pytest.raises(HyPlanValueError):
            open_file(doc, "x.json", b"[" * 200_000)


def test_takeoff_times_are_utc(doc, edits):
    f = edits.add_flight("X", "NASA_P3", "KEDW", takeoff_time="2027-06-15T09:00:00-07:00")["flight"]
    assert doc.flight(f)["takeoff_time"] == TAKEOFF
    assert doc.script(doc.flight(f)).takeoff_time.tzinfo == datetime.timezone.utc
