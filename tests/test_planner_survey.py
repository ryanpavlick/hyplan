"""Tests for the planner's flight boxes, optimizing and line tools (no browser)."""

import copy
import datetime
from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pytest
from pyproj import Geod
from shapely.geometry import LineString, Point

import hyplan.planner.edits
import hyplan.planner.survey
import hyplan.satellites
import hyplan.script
from hyplan.exceptions import HyPlanValueError
from hyplan.planner.document import PlannerDocument
from hyplan.planner.edits import Edits
from hyplan.planner.survey import rectangle
from hyplan.script import step_from_object
from hyplan.units import ureg
from hyplan.waypoint import Waypoint

GEOD = Geod(ellps="WGS84")
TAKEOFF = "2027-06-15T16:00:00+00:00"
AIRPORTS = {
    "KEDW": (34.905, -117.884, 2300), "KPMD": (34.629, -118.085, 2543),
    "KBOI": (43.564, -116.223, 2871), "SEQU": (0.0, -60.0, 100)}


def airport(code):
    if code not in AIRPORTS:
        raise HyPlanValueError(f"no airport {code}")
    lat, lon, feet = AIRPORTS[code]
    return SimpleNamespace(latitude=lat, longitude=lon, elevation=feet * ureg.foot,
                           icao_code=code, name=code)


@pytest.fixture(autouse=True)
def airports(monkeypatch):
    for module in (hyplan.script, hyplan.planner.edits):
        monkeypatch.setattr(module, "Airport", airport)


@pytest.fixture
def doc():
    return PlannerDocument()


@pytest.fixture
def edits(doc):
    return Edits(doc)


@pytest.fixture
def flight(edits):
    return edits.add_flight("High", "NASA_ER2", "KEDW", takeoff_time=TAKEOFF)["flight"]


def steps(doc, f):
    return doc.flight(f)["steps"]


def line(lat, name="", west=-119.0, east=-118.0, altitude_ft=60_000):
    return {"do": "line", "from": [lat, west], "to": [lat, east],
            "altitude_ft": altitude_ft, **({"name": name} if name else {})}


def nmi(a, b):
    return GEOD.inv(a[1], a[0], b[1], b[0])[2] / 1852


def minutes(doc, f):
    told = doc.describe_flight(f)
    assert not told["problem"]
    return told["total_min"]


class TestBoxes:
    @pytest.mark.parametrize("heading", ["sun", "long"])
    def test_box_by_size_keeps_how_its_heading_is_found(self, doc, edits, flight, heading):
        box = edits.add_box(flight, center=[36, -119], length_nmi=60, width_nmi=20,
                            spacing_nmi=5, altitude_ft=60_000, heading=heading)["box"]
        assert edits.box(box)["heading"] == heading

    @pytest.mark.parametrize("turned", [20, 52.5])
    def test_best_heading_is_no_worse_than_long_or_now(self, doc, edits, flight, turned):
        box = edits.add_box(
            flight, rectangle((36.2, -118.6), 80, 12, turned),
            spacing_nmi=3, altitude_ft=60_000, heading=turned)["box"]
        now = minutes(doc, flight)
        edits.set_box(box, {"heading": "long"})
        long = minutes(doc, flight)
        edits.set_box(box, {"heading": turned})
        edits.best_heading(box, 45)
        assert minutes(doc, flight) <= min(now, long) + 1e-6

    def test_redraw_replaces_pieces_and_copies(self, doc, edits, flight):
        area = rectangle((36.2, -118.6), 60, 20, 90)
        box = edits.add_box(flight, area, spacing_nmi=5, altitude_ft=60_000)["box"]
        before = copy.deepcopy(steps(doc, flight))
        edits.change_lines(flight, [2], "split", max_nmi=20)
        edits.change_lines(flight, [0], "copies", count=2, spacing_nmi=1)
        assert len(steps(doc, flight)) > len(before) + 3
        edits.redraw_box(box)
        assert steps(doc, flight) == before

    def test_split_over_flights_lets_go_of_the_box(self, doc, edits, flight):
        area = rectangle((36.2, -118.6), 60, 20, 90)
        edits.add_box(flight, area, spacing_nmi=3, altitude_ft=60_000, name="Lake")
        names = sorted(s["name"] for s in steps(doc, flight))
        got = edits.optimize(flight, method="quick", split=True, max_hours=2.5)
        assert len(got["flights"]) > 1
        assert "lines of Lake are now ordinary" in got["message"]
        assert not doc.data["boxes"]
        every = [s for f in doc.flights for s in f["steps"]]
        assert sorted(s["name"] for s in every) == names
        assert not any("box" in s for s in every)

    def test_box_stays_when_one_flight_is_enough(self, doc, edits, flight):
        area = rectangle((36.2, -118.6), 30, 6, 90)
        box = edits.add_box(flight, area, spacing_nmi=3, altitude_ft=60_000)["box"]
        edits.optimize(flight, method="quick", split=True)
        assert edits.box(box)
        assert all(s["box"] == box for s in steps(doc, flight))

    @pytest.mark.parametrize("settings", [{"agl_ft": 20_000}, {"terrain": True}])
    def test_terrain_across_the_date_line(self, monkeypatch, doc, edits, flight, settings):
        seen = []

        def lines(sensor, altitude, shape, *args, **kwargs):
            seen.append(shape.bounds)
            return []

        monkeypatch.setattr(hyplan.planner.survey, "box_around_polygon_terrain", lines)
        with pytest.raises(HyPlanValueError, match="date line"):
            edits.add_box(flight, [[-17, 179], [-17, -179], [-16, -179], [-16, 179]],
                          sensor="AVIRIS-3", altitude_ft=30_000, **settings)
        assert not seen
        for west, east in ((179, 180), (-180, -179)):  # touching it is fine
            with pytest.raises(HyPlanValueError, match="No lines"):
                edits.add_box(flight, [[-17, east], [-17, west], [-16, west], [-16, east]],
                              sensor="AVIRIS-3", altitude_ft=30_000, **settings)
            assert seen.pop() == (west, -17, east, -16)


class TestOptimize:
    REPEAT = (line(36.0, "C"), {"do": "repeat", "times": 3}, line(36.8, "A"),
              {"do": "end_repeat"}, line(36.2, "D"), line(36.1, "B"))

    def test_repeated_steps_stay(self, doc, edits, flight):
        edits.add_steps(flight, list(self.REPEAT))
        edits.optimize(flight, method="quick")
        after = [s.get("name", s["do"]) for s in steps(doc, flight)]
        assert after[1:4] == ["repeat", "A", "end_repeat"]
        assert sorted(after[:1] + after[4:]) == ["B", "C", "D"]

    @pytest.mark.parametrize("how", [{"split": True}, {"steps": [0, 2, 4]}])
    def test_repeated_steps_cannot_be_chosen(self, doc, edits, flight, how):
        edits.add_steps(flight, list(self.REPEAT))
        before = copy.deepcopy(doc.data)
        with pytest.raises(HyPlanValueError, match="Step 3 is inside a repeat"):
            edits.optimize(flight, method="quick", **how)
        assert doc.data == before

    def test_steps_between_a_jump_and_its_label_stay(self, doc, edits, flight):
        edits.add_steps(flight, [
            {"do": "label", "label": "again"}, line(36.0, "A"), line(36.2, "B"),
            {"do": "go_to", "label": "AGAIN"}])
        with pytest.raises(HyPlanValueError, match="no lines"):
            edits.optimize(flight, method="quick")

    def test_split_keeps_a_line_that_does_not_fit(self, doc, edits, flight):
        edits.add_steps(flight, [
            line(36.3, "x"), line(36, east=-117), line(36, east=-117, altitude_ft=3000)])
        got = edits.optimize(
            flight, method="quick", split=True, max_hours=1.9, per_day_hours=1.9)
        every = [s["altitude_ft"] for f in doc.flights for s in f["steps"]]
        assert sorted(every) == [3000, 60_000, 60_000]
        assert "1 could not be reached" in got["message"]

    @pytest.mark.parametrize("method", ["quick", "best"])
    def test_split_follows_the_aircraft(self, doc, edits, method):
        if method == "best":
            pytest.importorskip("ortools")
        f = edits.add_flight("Go", "NASA_ER2", "KEDW", "KBOI", takeoff_time=TAKEOFF)["flight"]
        edits.add_steps(f, [line(35.5 + k / 10, str(k), -119.5, -117.5) for k in range(10)])
        got = edits.optimize(f, method=method, split=True, max_hours=2.6, seconds=1)
        flights = [doc.flight(i) for i in got["flights"]]
        assert flights == doc.flights
        assert (flights[0]["start"], flights[-1]["finish"]) == ("KEDW", "KBOI")
        names = [s["name"] for f in flights for s in f["steps"] if s["do"] == "line"]
        assert sorted(names) == sorted(map(str, range(10)))
        landed = None
        for f in flights:
            took = minutes(doc, f["id"])
            assert took < 2.6 * 60 + 5
            off = datetime.datetime.fromisoformat(f["takeoff_time"])
            if landed is not None:
                assert f["start"] == landed[0]
                assert off >= landed[1] + datetime.timedelta(minutes=30)
            landed = f["finish"], off + datetime.timedelta(minutes=took)

    def test_split_with_ferries(self, monkeypatch, doc, edits, flight):
        """A ferry can come first, and the steps stay in the flight with work."""
        edits.add_steps(flight, [line(43, "A"), line(43.2, "B")])
        edw, boi = airport("KEDW"), airport("KBOI")
        ferry = Waypoint(39, -117, 0, 40_000 * ureg.foot, name="Ferry")

        def optimizer(self, aircraft, items, *args):
            legs = [(edw, boi, [ferry], True), (boi, boi, items[:1], False),
                    (boi, boi, items[1:], False)]
            return {"sorties": [SimpleNamespace(
                takeoff_airport=a, return_airport=b, flight_sequence=s, is_ferry=f,
                estimated_time=1.0, day=1) for a, b, s, f in legs]}, "a stub"

        monkeypatch.setattr(Edits, "_optimizer", optimizer)
        got = edits.optimize(flight, split=True)
        assert [f["name"] for f in doc.flights] == ["High 1 ferry", "High", "High 3"]
        assert [(f["start"], f["finish"]) for f in doc.flights] == [
            ("KEDW", "KBOI"), ("KBOI", "KBOI"), ("KBOI", "KBOI")]
        assert doc.flights[0]["steps"] == [step_from_object(ferry)]
        assert [f["id"] for f in doc.flights] == got["flights"]
        assert "1 of them only moves the aircraft" in got["message"]
        off = [f["takeoff_time"] for f in doc.flights]
        assert off == sorted(off) and len(set(off)) == 3

    def test_landing_step_goes_where_the_flight_ends(self, doc, edits, flight):
        edits.add_steps(flight, [
            {"do": "takeoff", "altitude_ft": 60_000, "toward": [36, -119]}, line(36, "A"),
            line(36.2, "B"), {"do": "land", "at": "KPMD"}])
        edits.optimize(flight, method="quick", split=True)
        assert doc.flight(flight)["finish"] == "KPMD"
        assert steps(doc, flight)[-1] == {"do": "land", "at": "KPMD"}
        assert steps(doc, flight)[0]["do"] == "takeoff"
        minutes(doc, flight)


class TestValues:
    """Steps whose settings come from earlier steps."""

    def values(self, edits, flight, how):
        setters = {
            "variable": ({"do": "set", "variable": "h", "value": 60_000}, "=$h"),
            "usual": ({"do": "defaults", "altitude_ft": 60_000}, None),
            "state": ({"do": "takeoff", "altitude_ft": 60_000, "toward": [36, -119]},
                      "=altitude_ft"),
        }
        first, altitude = setters[how]
        edits.doc.flight(flight)["steps"] = [
            first, *(line(a, str(a), altitude_ft=altitude) for a in (36.0, 36.8, 36.2, 36.6, 36.4))]

    @pytest.mark.parametrize("how", ["variable", "usual", "state"])
    def test_tools_understand_them(self, doc, edits, flight, how):
        self.values(edits, flight, how)
        before = minutes(doc, flight)
        assert [r["altitude_ft"] for r in edits.line_report(flight)] == [60_000] * 5
        length = nmi(steps(doc, flight)[1]["from"], steps(doc, flight)[1]["to"])
        edits.change_lines(flight, [1], "lengthen", end_nmi=5)
        one = steps(doc, flight)[1]
        assert nmi(one["from"], one["to"]) == pytest.approx(length + 5, abs=0.01)
        assert one["altitude_ft"] == (None if how == "usual" else
                                      "=$h" if how == "variable" else "=altitude_ft")
        assert "shorter" in edits.optimize(flight, method="quick")["message"]
        assert minutes(doc, flight) < before
        assert [r["altitude_ft"] for r in edits.line_report(flight)] == [60_000] * 5
        if how == "variable":
            assert all(s["altitude_ft"] == "=$h" for s in steps(doc, flight)[1:])

    def test_split_takes_the_values_along(self, doc, edits, flight):
        self.values(edits, flight, "variable")
        edits.optimize(flight, method="quick", split=True, max_hours=2)
        assert len(doc.flights) > 1
        for f in doc.flights:
            minutes(doc, f["id"])
            assert {r["altitude_ft"] for r in edits.line_report(f["id"])} == {60_000}
        assert doc.flights[1]["steps"][0]["altitude_ft"] == 60_000

    def test_order_does_not_change_an_altitude(self, doc, edits, flight):
        """A variable set between lines means something else before and after."""
        doc.data["places"]["P"] = {"latitude": 36.0, "longitude": -119.0}
        self.values(edits, flight, "variable")
        mine = steps(doc, flight)
        mine[1]["from"] = "P"
        mine.insert(3, {"do": "set", "variable": "h", "value": 50_000})
        want = {r["name"]: r["altitude_ft"] for r in edits.line_report(flight)}
        assert set(want.values()) == {50_000, 60_000}
        assert "shorter" in edits.optimize(flight, method="quick")["message"]
        assert {r["name"]: r["altitude_ft"] for r in edits.line_report(flight)} == want
        assert any("P" in (s.get("from"), s.get("to")) for s in mine)  # places are kept

    def test_order_does_not_change_a_place(self, doc, edits, flight):
        """A place that a later step moves cannot be named by a step moved after it."""
        doc.data["places"]["P"] = {"latitude": 36.9, "longitude": -119.0}
        doc.flight(flight)["steps"] = [
            {"do": "takeoff", "altitude_ft": 60_000, "toward": [36, -119]},
            {**line(36.9, "A"), "from": "P"}, line(35.6, "B"),
            {"do": "set_place", "place": "p", "at": [38, -121]},
            line(36.5, "C"), line(35.5, "D"), line(36.7, "E")]
        want = {r["name"]: r["nmi"] for r in edits.line_report(flight)}
        assert "shorter" in edits.optimize(flight, method="quick")["message"]
        names = [s.get("name", s["do"]) for s in steps(doc, flight)]
        assert names.index("A") > names.index("set_place")
        assert {r["name"]: r["nmi"] for r in edits.line_report(flight)} == want

    def test_order_does_not_change_a_speed(self, doc, edits, flight):
        mine = [line(36.9, "A"), line(35.6, "B"), {"do": "defaults", "speed_kt": 300},
                line(36.5, "C"), line(35.5, "D"), line(36.7, "E")]
        doc.flight(flight)["steps"] = copy.deepcopy(mine)
        with pytest.raises(HyPlanValueError, match="change its speed"):
            edits.optimize(flight, method="quick")
        assert steps(doc, flight) == mine
        for step in mine[:2]:
            step["speed_kt"] = 400
        doc.flight(flight)["steps"] = copy.deepcopy(mine)
        assert "shorter" in edits.optimize(flight, method="quick")["message"]
        assert {s["name"]: s["speed_kt"] for s in steps(doc, flight) if s["do"] == "line"} \
            == pytest.approx({"A": 400, "B": 400, "C": 300, "D": 300, "E": 300})

    def test_split_takes_a_heading_along(self, doc, edits, flight):
        doc.flight(flight)["steps"] = [{"do": "set", "variable": "c", "value": 90}, *(
            {"do": "waypoint", "at": [35.5 + k / 4, -119], "heading": "=c",
             "altitude_ft": 60_000, "hold_min": 30} for k in range(4))]
        edits.optimize(flight, method="quick", split=True, max_hours=2.5)
        assert len(doc.flights) > 1
        for f in doc.flights:
            minutes(doc, f["id"])
        assert {s["heading"] for s in doc.flights[1]["steps"]} == {90}

    def test_count_is_not_an_older_variable(self, doc, edits, flight):
        doc.flight(flight).update(takeoff_time="", steps=[
            {"do": "set", "variable": "n", "value": 50_000},
            {"do": "for", "variable": "n", "start": 30_000, "stop": 40_000, "by": 10_000},
            line(36, altitude_ft="=n"), {"do": "end_for"}])
        with pytest.raises(HyPlanValueError, match=r"Step 3: .*'n' is not defined"):
            edits.line_report(flight)

    def test_values_without_flying(self, doc, edits, flight):
        """Without a takeoff time nothing is flown, but most values are known."""
        self.values(edits, flight, "variable")
        edits.set_flight(flight, {"takeoff_time": ""})
        assert edits.line_report(flight)[0]["altitude_ft"] == 60_000
        steps(doc, flight)[1:1] = [
            {"do": "if", "test": "minutes > 5"}, {"do": "set", "variable": "h", "value": 1},
            {"do": "end_if"}]
        with pytest.raises(HyPlanValueError, match=r"Step 5: .*'h' is not defined"):
            edits.line_report(flight)

    def test_line_flown_in_several_places(self, doc, edits, flight):
        doc.data["places"]["A"] = {"latitude": 36.0, "longitude": -119.0}
        edits.add_steps(flight, [
            {"do": "for", "variable": "n", "start": 1, "stop": 3},
            {"do": "line", "from": "=offset(A, n * 5, 0)", "to": "=offset(A, 40, 60)",
             "altitude_ft": 60_000}, {"do": "end_for"}])
        minutes(doc, flight)
        assert len(edits.line_report(flight)) == 1
        with pytest.raises(HyPlanValueError, match="different place each time"):
            edits.change_lines(flight, [1], "lengthen", end_nmi=5)


class TestLines:
    @pytest.mark.parametrize("takeoff", ["2027-03-21T13:00:00+00:00", "2027-06-21T14:00:00+00:00"])
    def test_toward_the_sun_after_noon(self, doc, edits, takeoff):
        f = edits.add_flight("E", "NASA_ER2", "SEQU", takeoff_time=takeoff)["flight"]
        edits.add_steps(f, [{"do": "waypoint", "at": [1, -60], "altitude_ft": 60_000,
                             "hold_min": 400}])
        minutes(doc, f)
        edits.add_line(f, "0, -60", 40, 0, toward_sun=True)
        new = steps(doc, f)[-1]
        heading = GEOD.inv(*new["from"][::-1], *new["to"][::-1])[0]
        assert heading < 0  # the sun is in the west by then

    def test_clip_across_the_date_line(self, doc, edits, flight):
        area = edits.add_annotation(
            "area", [[-17, 179], [-17, -179], [-16, -179], [-16, 179]])["annotation"]
        edits.add_steps(flight, [
            line(-16.5, "cut", 178, -178), line(-16.5, "in", 179.2, 179.8),
            line(-16.5, "out", 170, 172), line(-16.5, "far", -1, 1)])
        edits.change_lines(flight, [0, 1, 2, 3], "clip", area=area)
        assert [(s["name"], pytest.approx(s["from"][1]), pytest.approx(s["to"][1]))
                for s in steps(doc, flight)] == [("cut", 179, -179), ("in", 179.2, 179.8)]
        doc.flight(flight)["steps"] = [line(-16.5, "out", 170, 172)]
        with pytest.raises(HyPlanValueError, match="None of these lines"):
            edits.change_lines(flight, [0], "clip", area=area)

    def test_dropsonde_releases(self, doc, edits, flight):
        edits.add_steps(flight, [{"do": "waypoint", "at": [35.5, -119], "altitude_ft": 60_000},
                                 line(36, "A")])
        got = edits.add_releases(flight, [1], 20)
        marks = doc.data["annotations"]
        assert len(got["select"]) == len(marks) == 3
        assert [nmi(m["points"][0], (36, -119)) for m in marks] == pytest.approx([0, 20, 40], abs=0.1)
        edits.delete(refs=got["select"][:1])
        edits.add_releases(flight, [1], 30)
        assert [m["name"] for m in marks] == ["DS02", "DS03", "DS04", "DS05"]


class TestPasses:
    def passes(self, monkeypatch, tracks):
        """Stand-in for find_overpasses, which needs the network."""
        seen = []

        def find(satellite, region, begin, end):
            seen.append(region)
            rows = [{
                "satellite_name": satellite, "pass_start": pd.Timestamp(begin) + pd.Timedelta(after),
                "pass_end": pd.Timestamp(begin) + pd.Timedelta(after) + pd.Timedelta("1min"),
                "ground_track": LineString(track), "solar_zenith_at_center": 30.0,
                "geometry": Point(track[0])}
                for after, track in tracks if region.intersects(LineString(track))]
            return gpd.GeoDataFrame(rows, geometry="geometry" if rows else None)

        monkeypatch.setattr(hyplan.satellites, "find_overpasses", find)
        return seen

    def test_near_the_date_line(self, monkeypatch, edits, flight):
        seen = self.passes(monkeypatch, [
            ("2h", [(-179.7, -18), (-179.7, -16)]), ("0h", [(179.9, -18), (179.8, -16)]),
            ("1min", [(-179.9, -18), (-179.99, -16)]), ("5h", [(0, -18), (0, -16)])])
        got = edits.find_passes(flight, "PACE", "-17, 179.9")
        assert all(r.bounds[2] - r.bounds[0] < 2 for r in seen)
        assert any(r.contains(Point(179.9, -17)) for r in seen)
        assert any(r.contains(Point(-179.9, -17)) for r in seen)
        # Two parts of one pass count once, and the nearer part is kept.
        assert [(p["time"][11:13], round(p["lon"], 1)) for p in got] == [("16", 179.9), ("18", -179.7)]

    def test_elsewhere(self, monkeypatch, edits, flight):
        seen = self.passes(monkeypatch, [("0h", [(-119, 35), (-119, 37)])])
        assert len(edits.find_passes(flight, "PACE", "36, -119")) == 1
        assert len(seen) == 1
