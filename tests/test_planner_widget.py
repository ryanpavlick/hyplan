"""Weather, map layers and the messages between the planner's page and Python."""

import base64
import datetime
import io
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

import hyplan.planner.edits
import hyplan.planner.files
import hyplan.script
import hyplan.winds
from hyplan.exceptions import HyPlanValueError
from hyplan.planner import layers
from hyplan.planner.document import PlannerDocument
from hyplan.planner.edits import Edits, read_positions
from hyplan.planner.layers import (
    LAYER_KINDS,
    View,
    draw,
    nearest_time,
    read_kml,
    read_labels,
    wms_contents,
)
from hyplan.planner.weather import GridData, pressure_hpa, weather_data
from hyplan.units import ureg

anywidget = pytest.importorskip("anywidget")
xr = pytest.importorskip("xarray")

from hyplan.planner import widget as widget_module
from hyplan.planner.widget import Planner

UTC = datetime.timezone.utc
TAKEOFF = datetime.datetime(2027, 6, 15, 16, tzinfo=UTC)
MERCATOR = (-13_800_000.0, 3_760_000.0, -12_800_000.0, 4_720_000.0)
VIEW = {"when": TAKEOFF.timestamp() + 3600, "bounds": [-124, 32, -115, 39], "extent": list(MERCATOR),
        "crs": "EPSG:3857", "size": [300, 280]}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def airport(code):
        places = {"KEDW": (34.905, -117.884), "KPMD": (34.629, -118.085)}
        if code not in places:
            raise HyPlanValueError(f"no airport {code}")
        lat, lon = places[code]
        return SimpleNamespace(latitude=lat, longitude=lon, elevation=2300 * ureg.foot, icao_code=code, name=code,
                               altitude_msl=2300 * ureg.foot)

    monkeypatch.setattr(hyplan.script, "Airport", airport)
    monkeypatch.setattr(hyplan.planner.files, "Airport", airport, raising=False)
    monkeypatch.setattr(hyplan.planner.edits, "Airport", airport)
    monkeypatch.setattr(widget_module, "initialize_data", lambda: None)
    monkeypatch.setattr(widget_module, "elevations", lambda lat, lon: np.full(len(lat), 1000.0))


def forecast():
    lat, lon = np.arange(30, 42, 1.0), np.arange(-126, -112, 1.0)
    times = np.array(["2027-06-15T12", "2027-06-15T18", "2027-06-16T00"], dtype="datetime64[ns]")
    level = [1000, 500, 50]
    u = np.zeros((3, 3, len(lat), len(lon)))
    u += np.arange(3).reshape(3, 1, 1, 1) * 10 + np.array([0, 1, 2]).reshape(1, 3, 1, 1)
    dims = ("time", "level", "lat", "lon")
    data = xr.Dataset({"U": (dims, u), "V": (dims, -u), "O3": (dims, u + 50)},
                      coords={"time": times, "level": level, "lat": lat, "lon": lon})
    data.O3.attrs["units"] = "ppb"
    return data


class Page:
    """Stands in for the browser."""

    def __init__(self, planner):
        self.planner, self.sent, self.count = planner, [], 0
        planner.send = lambda message, *_: self.sent.append(json.loads(json.dumps(message)))

    def call(self, op, done=True, **args):
        self.count += 1
        self.sent.clear()
        self.planner._receive(None, {"id": self.count, "op": op, "args": args, "done": done}, None)
        (answer,) = [m for m in self.sent if m.get("id") == self.count]
        return answer

    def state(self):
        return [m for m in self.sent if m["kind"] == "state"][-1]


@pytest.fixture
def page():
    return Page(Planner(name="Test"))


@pytest.fixture
def flying(page):
    f = page.call("add_flight", name="High", aircraft="NASA_ER2", start="KEDW",
                  takeoff_time=TAKEOFF.isoformat(), altitude_ft=60_000)["result"]["flight"]
    page.call("add_steps", flight=f, steps=[{"do": "line", "from": [36, -119.6], "to": [36, -118.4], "name": "A"}])
    page.flight = f
    return page


class TestWeather:
    def test_pressure(self):
        assert pressure_hpa(0) == pytest.approx(1013.25, rel=1e-3)
        assert pressure_hpa(18_000) == pytest.approx(506, rel=0.01)
        assert pressure_hpa(60_000) == pytest.approx(71.7, rel=0.02)

    def test_grid_is_interpolated_in_time(self):
        data = weather_data(forecast())
        assert isinstance(data, GridData)
        assert set(data.fields) >= {"O3"}
        assert data.fields["O3"] == "ppb"

    def test_function(self):
        data = weather_data(lambda lat, lon, feet, when: lat * 2, label="test", units="K")
        assert list(data.fields.values()) == ["K"]

    def test_unusable_source(self):
        with pytest.raises(HyPlanValueError):
            weather_data(42)

    @pytest.mark.parametrize("winds", ["barbs", "arrows", "streamlines", "none"])
    @pytest.mark.parametrize("fill", ["filled", "lines"])
    def test_map_picture(self, flying, fill, winds):
        flying.planner.add_weather("model", forecast())
        layer = flying.call("add_layer", kind="weather", settings={
            "source": "model", "field": "O3", "fill": fill, "winds": winds})["result"]["layer"]
        content = flying.call("layer", layer=layer, view=VIEW, flight=flying.flight)["content"]
        assert content["type"] == "picture", content
        assert base64.b64decode(content["url"].split(",")[1])[:4] == b"\x89PNG"

    def test_follows_the_aircraft_or_keeps_to_a_height(self, flying):
        flying.planner.add_weather("model", forecast())
        layer = flying.call("add_layer", kind="weather", settings={"source": "model", "field": "O3"})["result"]["layer"]
        note = flying.call("layer", layer=layer, view=VIEW, flight=flying.flight)["content"]["note"]
        assert "15 Jun 17:00" in note and not note.startswith("18,000")
        flying.call("set_layer", layer=layer, values={"settings": {"height_ft": 18_000}})
        note = flying.call("layer", layer=layer, view=VIEW, flight=flying.flight)["content"]["note"]
        assert note.startswith("18,000 ft")

    def test_slice(self, flying):
        flying.planner.add_weather("model", forecast())
        layer = flying.call("add_layer", kind="weather", settings={"source": "model", "field": "O3"})["result"]["layer"]
        made = flying.call("slice", layer=layer, view=VIEW, top_ft=70_000, flight=flying.flight)["slice"]
        assert made["top_ft"] == 70_000 and made["legend"]["title"] == "O3 (ppb)"

    def test_color_limits(self, flying):
        flying.planner.add_weather("model", forecast())
        layer = flying.call("add_layer", kind="weather", settings={
            "source": "model", "field": "O3", "low": 40, "high": 90, "steps": 5})["result"]["layer"]
        content = flying.call("layer", layer=layer, view=VIEW, flight=flying.flight)["content"]
        assert content["legend"]["limits"] == [40, 50, 60, 70, 80, 90]
        flying.call("set_layer", layer=layer, values={"settings": {"high": 10}})
        content = flying.call("layer", layer=layer, view=VIEW, flight=flying.flight)["content"]
        assert content["type"] == "problem" and "above the lowest" in content["note"]


CAPABILITIES = b"""<?xml version="1.0"?>
<WMS_Capabilities xmlns="http://www.opengis.net/wms"><Capability><Layer><Title>All</Title>
<CRS>EPSG:3857</CRS><CRS>EPSG:9999</CRS>
<Layer><Title>Ozone</Title><Layer><Name>o3_850</Name><Title>Ozone, 850 hPa</Title><CRS>EPSG:4326</CRS>
<Style><Name>default</Name></Style><Style><Name>red</Name></Style>
<Dimension name="time" default="2027-06-15T18:00Z">2027-06-15T12:00Z/2027-06-16T00:00Z/PT6H</Dimension>
<Dimension name="elevation" default="850">1000,850,500</Dimension></Layer></Layer>
</Layer></Capability></WMS_Capabilities>"""


class TestLayers:
    @pytest.fixture
    def doc(self):
        doc = PlannerDocument()
        edits = Edits(doc)
        f = edits.add_flight("High", "NASA_ER2", "KEDW", takeoff_time=TAKEOFF.isoformat(), altitude_ft=60_000)["flight"]
        edits.add_steps(f, [{"do": "line", "from": [36, -119.6], "to": [36, -118.4]}])
        doc.flight(f)["sensor"] = "AVIRIS-3"
        return doc

    def content(self, doc, kind, **settings):
        view = View(when=TAKEOFF.timestamp(), bounds=(-124, 32, -115, 39), extent=MERCATOR, size=(300, 280),
                    flight=doc.flights[0]["id"])
        defaults = {s["key"]: s["default"] for s in LAYER_KINDS[kind].settings if s.get("default") is not None}
        return draw(doc, {"id": "x", "kind": kind, "settings": {**defaults, **settings}}, view)

    @pytest.mark.parametrize("kind", ["rings", "night", "geostationary", "reach", "swaths", "coast"])
    def test_shapes(self, doc, kind):
        made = self.content(doc, kind)
        assert made["type"] == "shapes" and made["data"]["features"]
        json.dumps(made, allow_nan=False)

    def test_rings_are_at_their_distance(self, doc):
        from pyproj import Geod
        made = self.content(doc, "rings", center="36, -119", spacing_nmi=50, count=2, bearings=0)
        ring = np.array(made["data"]["features"][0]["geometry"]["coordinates"]).reshape(-1, 2)
        _, _, d = Geod(ellps="WGS84").inv(np.full(len(ring), -119.0), np.full(len(ring), 36.0), ring[:, 0], ring[:, 1])
        assert d / 1852 == pytest.approx(50, rel=1e-3)

    def test_night_side(self, doc):
        from shapely.geometry import Point, shape
        night = shape(self.content(doc, "night")["data"]["features"][0]["geometry"])
        assert not night.contains(Point(-60, 20))  # 16 UTC: noon over the Atlantic
        assert night.contains(Point(120, 0)) and night.contains(Point(0, -85))

    def test_labels(self):
        assert read_labels("Site 36.1 -119.1\n# no\nOther, 35.1, -118.1\n") == [
            ("Site", (36.1, -119.1)), ("Other", (35.1, -118.1))]

    def test_kml(self):
        text = (b"<kml xmlns='http://www.opengis.net/kml/2.2'><Placemark><name>A</name>"
                b"<LineString><coordinates>-119,35,0 -118,36,0</coordinates></LineString></Placemark></kml>")
        shapes, pictures = read_kml(text)
        assert len(shapes) == 1 and not pictures

    def test_picture_by_its_corners(self, doc):
        image = pytest.importorskip("PIL.Image")
        raw = io.BytesIO()
        image.new("RGB", (20, 10), "red").save(raw, "PNG")
        made = self.content(doc, "picture", file={"name": "a.png", "data": base64.b64encode(raw.getvalue()).decode()},
                            west=-121, east=-119, south=34, north=36)
        assert made["type"] == "picture" and made["extent"] == [-121, 34, -119, 36]

    def test_wms_contents_and_times(self, monkeypatch):
        monkeypatch.setattr(layers, "_capabilities", lambda url, now: CAPABILITIES)
        (layer,) = wms_contents("https://example.com/wms")
        assert layer["crs"] == ["EPSG:3857", "EPSG:4326"]
        assert layer["styles"] == ["default", "red"]
        assert layer["dimensions"]["elevation"]["default"] == "850"
        assert nearest_time(layer["times"], TAKEOFF).startswith("2027-06-15T12:00")
        assert nearest_time(layer["times"], TAKEOFF + datetime.timedelta(hours=3)).startswith("2027-06-15T18:00")

    def test_not_a_map_service(self, monkeypatch):
        monkeypatch.setattr(layers, "_capabilities", lambda url, now: b"<html><p>")
        with pytest.raises(HyPlanValueError, match="not a web map service"):
            wms_contents("https://example.com/")


class TestMessages:
    def test_hello(self, page):
        answer = page.call("hello")
        assert {"steps", "layers", "patterns", "aircraft", "exports"} <= set(answer["catalog"])
        assert page.state()["doc"]["name"] == "Test"

    def test_a_drag_is_one_undo_step(self, flying):
        refs = ["s:0:to"]
        for lon in (-118.3, -118.2):
            flying.call("move", done=False, refs=refs, to=[[36, lon]], flight=flying.flight)
        state = flying.call("move", refs=refs, to=[[36, -118.1]], flight=flying.flight)
        assert state["doc"]["flights"][0]["steps"][0]["to"] == [36, -118.1]
        flying.call("undo")
        assert flying.state()["doc"]["flights"][0]["steps"][0]["to"] == [36, -118.4]

    def test_problem_changes_nothing(self, flying):
        before = flying.planner.document.data
        answer = flying.call("add_steps", flight="nope", steps=[])
        assert answer["problem"] and answer["doc"]["flights"] == json.loads(json.dumps(before["flights"]))

    def test_unknown_request(self, page):
        assert "Unknown request" in page.call("__init__")["problem"]

    def test_only_changed_flights_are_sent(self, flying):
        flying.call("add_flight", name="Low", aircraft="NASA_P3", start="KPMD", takeoff_time=TAKEOFF.isoformat())
        state = flying.call("set_step", flight=flying.flight, step=0, values={"altitude_ft": 55_000})
        assert [f["id"] for f in state["flights"]] == [flying.flight]

    def test_save_open_and_download(self, flying, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert flying.call("save")["ask"]
        assert flying.call("save", name="day")["saved"] == "day.json"
        assert not flying.planner.document.changed
        other = Page(Planner(name="Other"))
        assert other.call("save", name="day.json")["exists"]
        data = flying.call("download")["file"]["data"]
        other.call("open", name="day.json", data=data)
        assert other.planner.mission["High"].duration == flying.planner.mission["High"].duration

    def test_export_makes_what_it_can(self, flying):
        flying.call("add_flight", name="Low", aircraft="NASA_P3", start="KPMD", takeoff_time=TAKEOFF.isoformat())
        low = flying.planner.document.flights[1]["id"]
        flying.call("add_steps", flight=low, steps=[{"do": "waypoint", "at": [36, -119]}])
        made = flying.call("export", kinds=["gpx", "goddard"])
        assert made["file"]["name"].endswith(".zip") and "no P-3" in made["left_out"]
        assert "left_out" not in flying.call(
            "export", kinds=["goddard"], options={"goddard_aircraft": "DC-8"})

    def test_ground(self, flying):
        ground = flying.call("ground", flight=flying.flight)["ground"]
        assert set(ground["ft"]) == {1000} and ground["min"][0] == 0

    def test_layers_are_undone_ordered_and_shared(self, flying):
        rings = flying.call("add_layer", kind="rings", settings={})["result"]["layer"]
        picture = flying.call("add_layer", kind="wms", settings={})["result"]["layer"]
        order = [x["id"] for x in flying.planner.document.data["layers"]]
        assert order == [picture, rings]  # pictures go under lines
        data = flying.call("layer_set")["file"]["data"]
        flying.call("undo")
        assert len(flying.planner.document.data["layers"]) == 1
        other = Page(Planner())
        other.call("layer_set", data=data)
        assert [x["kind"] for x in other.planner.document.data["layers"]] == ["wms", "rings"]

    def test_view_is_kept_but_not_undone(self, flying):
        undo = len(flying.planner.document.undo_stack)
        flying.call("set_view", values={"projection": "EPSG:3413"})
        assert flying.planner.document.data["view"]["projection"] == "EPSG:3413"
        assert len(flying.planner.document.undo_stack) == undo

    def test_page_is_complete(self):
        script = widget_module._script()
        assert "export default" in script and script.count("export default") == 1
        assert ".hpl" in script


class TestState:
    """What the page is told, and that it is always told something."""

    def points(self, page, *at, flight=None):
        page.call("add_steps", flight=flight or page.flight, steps=[
            {"do": "waypoint", "at": p, "name": f"W{i}"} for i, p in enumerate(at)])

    def checks(self, state, about="terrain"):
        return [c for c in state["checks"] if c.get("about") == about]

    def test_an_edit_that_cannot_be_planned_is_answered(self, flying):
        self.points(flying, [36, -118], [36.5, -118])
        flying.call("add_steps", flight=flying.flight, steps=[
            {"do": "fly_to", "to": [37, -118]}, {"do": "fly_to", "to": [37.5, -118]}])
        answer = flying.call("set_step", flight=flying.flight, step=4, values={"speed_kt": 0})
        assert answer["problem"] or answer["flights"][0]["problem"]
        assert "catalog" in flying.call("hello")
        assert "This did not work" not in flying.call(
            "set_flight", flight=flying.flight, values={"notes": "x"})["problem"]

    def test_an_edit_whose_state_cannot_be_made_is_taken_back(self, flying, monkeypatch):
        doc, describe = flying.planner.document, PlannerDocument.describe_flight
        before, undo = json.dumps(doc.data), len(doc.undo_stack)

        def fails(self, ref, sun=True):
            if self.flight(ref)["name"] == "Bad":
                raise ZeroDivisionError("x")
            return describe(self, ref, sun)

        monkeypatch.setattr(PlannerDocument, "describe_flight", fails)
        answer = flying.call("set_flight", flight=flying.flight, values={"name": "Bad"})
        assert "ZeroDivisionError" in answer["problem"]
        assert json.dumps(doc.data) == before and len(doc.undo_stack) == undo
        bad = json.dumps({**doc.data, "flights": [{**doc.data["flights"][0], "name": "Bad"}]})
        answer = flying.call("open", name="bad.json", data=base64.b64encode(bad.encode()).decode())
        assert answer["problem"] and json.dumps(doc.data) == before and len(doc.undo_stack) == undo
        monkeypatch.setattr(Planner, "_send_state", lambda *a, **k: 1 / 0)
        assert flying.call("set_flight", flight=flying.flight, values={"notes": "x"})["problem"]

    def test_undo_brings_back_all_of_a_flight(self, flying):
        flying.call("remove_flight", flight=flying.flight)
        flying.call("undo")
        (flight,) = flying.state()["flights"]
        assert flight["track"] and flight["rows"]
        flying.call("redo")
        flying.call("undo")
        assert flying.state()["flights"]

    def test_terrain_checks_end_when_the_route_changes(self, flying, monkeypatch):
        monkeypatch.setattr(widget_module, "validate_flight_plan", lambda *a, **k: [])
        flying.call("add_place", name="A", position="36.5, -118")
        flying.call("add_place", name="Other", position="30, -100")
        self.points(flying, "A")
        flying.call("check_terrain")
        assert self.checks(flying.state())
        assert self.checks(flying.call("move", refs=["p:Other"], to=[[31, -100]]))
        assert self.checks(flying.call("set_flight", flight=flying.flight, values={"color": "#123456"}))
        assert not self.checks(flying.call("move", refs=["p:A"], to=[[37, -118]]))

    def test_airspace_check_does_not_keep_old_terrain_results(self, flying, monkeypatch):
        monkeypatch.setattr(widget_module, "validate_flight_plan", lambda *a, **k: [])
        monkeypatch.setattr(layers, "_us_airspace", lambda *a: [])
        self.points(flying, [36.5, -118])
        flying.call("check_terrain")
        flying.call("move", done=False, refs=["s:0:at"], to=[[37, -118]], flight=flying.flight)
        flying.call("check_airspace")
        assert self.checks(flying.state(), "airspace") and not self.checks(flying.state())

    def test_airspace_across_the_date_line(self, flying, monkeypatch):
        space = SimpleNamespace(
            name="R-1", airspace_class="RESTRICTED", floor_ft=0, ceiling_ft=99_999,
            ceiling_unlimited=False, geometry=shapely.box(-176, 50, -174, 54))
        monkeypatch.setattr(layers, "_us_airspace", lambda kind, *a: [space] if kind == "sua" else [])
        f = flying.call("add_flight", name="Far", aircraft="NASA_ER2", start="52, 176",
                        takeoff_time=TAKEOFF.isoformat(), altitude_ft=60_000)["result"]["flight"]
        self.points(flying, [52, 179], [52, -172], flight=f)
        flying.call("check_airspace")
        (found,) = [c for c in self.checks(flying.state(), "airspace") if c["flight"] == f]
        assert found["level"] == "warning" and "R-1" in found["text"]

    def test_export_of_no_flights(self, flying, tmp_path):
        with pytest.raises(HyPlanValueError):
            flying.planner.export("text", flights=[], folder=tmp_path)
        assert not list(tmp_path.iterdir())

    def test_waypoint_times_are_arrivals_in_flights_with_maneuvers(self, flying):
        self.points(flying, [36.5, -118], [36.5, -116])

        def times():
            rows = flying.planner.document.describe_flight(flying.flight)["rows"]
            return [r["min"] for r in rows if r["name"] in ("W0", "W1")]

        before = times()
        flying.call("add_steps", flight=flying.flight, steps=[{"do": "turn", "angle": 90}])
        assert times() == pytest.approx(before, abs=3)
        assert times()[1] > times()[0] + 5

    def test_each_flight_has_its_own_forecast(self, flying, monkeypatch):
        monkeypatch.setattr(hyplan.winds, "wind_field_from_plan", lambda *a, **k: forecast_winds())
        monkeypatch.setattr(widget_module, "weather_data", lambda source: weather_data(lambda *a: 1))
        low = flying.call("add_flight", name="Low", aircraft="NASA_P3", start="KPMD",
                          takeoff_time=TAKEOFF.isoformat())["result"]["flight"]
        self.points(flying, [60, -150], flight=low)
        winds = flying.planner.document.winds

        def get(flight):
            return flying.call("get_forecast", flight=flight, source="NOAA GFS forecast")["result"]["weather"]

        first = get(flying.flight)
        held = winds[first]
        flying.call("add_layer", kind="weather", settings={"source": first})
        stamp = flying.state()["doc"]["layers"][0]["stamp"]
        second = get(low)
        assert first != second and "High" in first and "2027" in first
        assert winds[first] is held
        flying.call("set_flight", flight=flying.flight, values={"name": "Renamed"})
        assert get(flying.flight) == first
        assert winds[first] is not held and len(winds) == 2
        assert flying.state()["doc"]["layers"][0]["stamp"] != stamp

    def test_a_new_file_of_the_same_name_has_a_new_stamp(self, flying):
        layer = flying.call("add_layer", kind="labels", settings={
            "file": {"name": "a.txt", "data": "QSAxIDI="}})["result"]["layer"]
        first = flying.state()["doc"]["layers"][0]
        assert first["settings"]["file"] == {"name": "a.txt"}
        flying.call("set_layer", layer=layer, values={"settings": {"file": {"name": "a.txt", "data": "QiAxIDI="}}})
        assert flying.state()["doc"]["layers"][0]["stamp"] != first["stamp"]

    def test_export_asks_before_replacing_files(self, flying, tmp_path):
        made = flying.call("export", kinds=["gpx"], folder=str(tmp_path))["saved"][0]
        (tmp_path / made).write_text("by hand")
        answer = flying.call("export", kinds=["gpx"], folder=str(tmp_path))
        assert answer["exists"] == [made] and (tmp_path / made).read_text() == "by hand"
        assert flying.call("export", kinds=["gpx"], folder=str(tmp_path), replace=True)["saved"] == [made]
        assert (tmp_path / made).read_text() != "by hand"

    def test_save_as_asks_even_for_the_open_file(self, flying, tmp_path):
        name = str(tmp_path / "day.json")
        assert flying.call("save", name=name)["saved"]
        assert flying.call("save", name=name)["exists"] == "day.json"
        assert flying.call("save")["saved"] == "day.json"

    def test_from_python(self, flying, tmp_path):
        with pytest.raises(HyPlanValueError, match="no flights yet"):
            Planner().sequence()
        with pytest.raises(HyPlanValueError, match="no option coordformat"):
            flying.planner.export("gpx", folder=tmp_path, coordformat="x")
        assert flying.planner.export(
            "goddard", folder=tmp_path, goddard_aircraft="DC-8", pi_name="", institution="",
            coord_format="DDM", magnetic=False, sections=None)


def forecast_winds():
    from hyplan.winds import ConstantWindField
    return ConstantWindField(10 * ureg.knot, 270)


class TestEditing:
    @pytest.fixture
    def doc(self):
        return PlannerDocument()

    @pytest.fixture
    def edits(self, doc):
        return Edits(doc)

    @pytest.fixture
    def flight(self, edits):
        return edits.add_flight("High", "NASA_ER2", "KEDW", takeoff_time=TAKEOFF.isoformat(),
                                altitude_ft=60_000)["flight"]

    def names(self, doc):
        return [s.get("name") for s in doc.flights[0]["steps"] if s["do"] == "waypoint"]

    @pytest.mark.parametrize("row, name, feet", [
        ("1, 36.5, -119.2, 60000", "1", 60_000), ("36 30 N 119 12 W", "", None),
        ("N36 30.0 W119 12.0", "", None), ("A 36 30 N 119 12 W 5000", "A", 5_000),
        ("36.5 -119.2", "", None), ("A\t36 30.0\t-119 12.0\t10,000", "A", 10_000),
        ('A,36.5,-119.2,"10,000"', "A", 10_000), ("A, 36.5, -119.2, FL250", "A", 25_000),
        ("36.5, -119.2, FL250", "", 25_000), ("A;36.5;-119.2;5000 ft", "A", 5_000),
        ("A,36.5,-119.2,3048 m", "A", 10_000), ("A,36.5,-119.2,,a note", "A", None),
        ("36.5\t-119.2\tBuoy 1", "Buoy 1", None), ("A\t36.5, -119.2\t900", "A", 900),
        ("1, 36 30 N, 119 12 W", "1", None), ("S2 36.5 -119.2", "S2", None), ("N1,36.5,-119.2,900", "N1", 900),
        ("name, lat, lon\n1, 36.5, -119.2", "1", None), ("lat, lon\n36.5, -119.2", "", None)])
    def test_pasted_rows(self, doc, edits, flight, row, name, feet):
        edits.paste_rows(flight, row)
        (step,) = doc.flights[0]["steps"]
        assert step["at"] == pytest.approx([36.5, -119.2])
        assert step.get("name", "") == name
        assert step["altitude_ft"] == pytest.approx(feet or 60_000)

    @pytest.mark.parametrize("row, problem", [
        ("1, 36.5, -119.2", "two ways"), ("A,36,-119,high", "not an altitude"),
        ("A,36,-119,10,000", "without a comma"), ("A,36,-119,5,000 ft", "without a comma"),
        ("1 36 30 N 119 12 W", "two ways"), ("80W, 36N", "No positions"), ("A\t36\t-119\t1,5", "not an altitude"),
        ("A\t36,5\t-119,2", "no latitude|No positions"), ("name,lon,lat\nA,-19,36", "before the longitude")])
    def test_unclear_rows_are_refused(self, edits, flight, row, problem):
        with pytest.raises(HyPlanValueError, match=problem):
            edits.paste_rows(flight, row)

    def test_whole_numbers_as_latitude(self):
        assert read_positions("36, -75, 500\n-36, -75, 80") == [
            ("", (36, -75), ["500"]), ("", (-36, -75), ["80"])]

    def test_places_never_replace_others(self, doc, edits):
        made = edits.places_from_text("\n".join(f"{i}.5, 10" for i in range(4)))["select"]
        assert made == ["p:P1", "p:P1_2", "p:P1_3", "p:P1_4"]
        assert [p["latitude"] for p in doc.data["places"].values()] == [0.5, 1.5, 2.5, 3.5]
        edits.add_place("A", [20, 20])
        edits.add_place("A_2", [10, 10])
        edits.places_from_text("A,36,-119,\"a, b\"")
        assert doc.data["places"]["A_2"]["latitude"] == 10
        assert doc.data["places"]["A_3"] == {"latitude": 36, "longitude": -119, "note": "a, b"}
        for _ in range(3):
            edits.add_place(position=[1, 1])
        edits.places_on_circle("A", 10, 2, prefix=None)
        assert "P01" in doc.data["places"]

    def box_then_points(self, edits, flight):
        box = edits.add_box(flight, [[36, -119], [36, -118], [36.5, -118], [36.9, -118.5], [36.5, -119]],
                            altitude_ft=60_000, spacing_nmi=5, heading=90)["box"]
        edits.add_steps(flight, [{"do": "waypoint", "at": [37, -119 + i / 10], "name": f"W{i}"} for i in range(5)])
        return box

    def test_delete_a_box_corner_and_a_step(self, doc, edits, flight):
        box = self.box_then_points(edits, flight)
        number = len(doc.flights[0]["steps"])
        edits.delete(flight, refs=[f"b:{box}:3", f"s:{number - 4}:at"])
        assert self.names(doc) == ["W0", "W2", "W3", "W4"]
        assert len(doc.flights[0]["steps"]) < number - 1  # fewer lines too

    @pytest.mark.parametrize("refs", [["p:A", "p:B"], ["p:B", "p:A"]])
    def test_delete_places_with_what_uses_them(self, doc, edits, flight, refs):
        edits.add_place("A", [36, -119])
        edits.add_place("B", formula="offset(A, 60, 90)")
        edits.add_steps(flight, [{"do": "waypoint", "at": "B"}])
        with pytest.raises(HyPlanValueError, match="High uses B"):
            doc.edit(lambda: edits.delete(flight, refs=refs))
        edits.delete(flight, refs=refs, steps=[0])
        assert not doc.data["places"] and not doc.flights[0]["steps"]

    def test_kept_versions_and_macros_follow_their_places(self, doc, edits, flight):
        edits.add_place("A", [36, -119])
        edits.add_steps(flight, [{"do": "waypoint", "at": "A"}])
        edits.save_version(flight, "first")
        edits.save_macro("leg", flight)
        edits.set_place("A", {"name": "Center"})
        edits.delete(flight, steps=[0])
        for user in ("version 'first' of High", "macro 'leg'"):
            with pytest.raises(HyPlanValueError, match=f"{user} uses Center"):
                doc.edit(lambda: edits.delete_places(["Center"]))
            if "version" in user:
                edits.restore_version(flight, doc.flights[0]["versions"][0]["id"])
                assert doc.flown(flight).problem == ""
                edits.delete_version(flight, doc.flights[0]["versions"][0]["id"])
                edits.delete(flight, steps=[0])
        edits.delete_macro("leg")
        edits.delete_places(["Center"])

    def test_a_version_keeps_the_sensor_but_not_a_lost_box(self, doc, edits, flight):
        box = self.box_then_points(edits, flight)
        edits.set_flight(flight, {"sensor": "AVIRIS-3"})
        edits.save_version(flight)
        edits.set_flight(flight, {"sensor": None, "altitude_ft": 50_000})
        edits.delete_box(box)
        edits.restore_version(flight, doc.flights[0]["versions"][0]["id"])
        assert doc.flights[0]["sensor"] == "AVIRIS-3" and doc.flights[0]["altitude_ft"] == 60_000
        assert doc.flights[0]["steps"][0]["do"] == "line"
        assert not any("box" in s for s in doc.flights[0]["steps"])

    def test_distance_after_a_pattern_is_from_its_end(self, doc, edits, flight):
        edits.add_pattern(flight, "racetrack", [36, -119], {"n_legs": 3})
        edits.add_by_distance(flight, 0, distance_nmi=50)
        row = doc.describe_flight(flight)["rows"][2]
        assert row["name"] == "Point 1" and row["leg_nmi"] == pytest.approx(50, abs=1)

    def test_snapped_box_corners_move_the_lines(self, doc, edits, flight):
        edits.add_steps(flight, [{"do": "waypoint", "at": [35.8, -118.2]}])
        other = edits.add_flight("Box", "NASA_ER2", "KEDW", takeoff_time=TAKEOFF.isoformat())["flight"]
        box = edits.add_box(other, [[36, -119], [36, -118], [36.5, -118], [36.5, -119]],
                            altitude_ft=60_000, spacing_nmi=5, heading=90)["box"]
        for change in (lambda: edits.snap([f"b:{box}:1"], other),
                       lambda: edits.set_position(f"b:{box}:1", "36.1, -118.1")):
            before = json.dumps(doc.flight(other)["steps"])
            change()
            now = json.dumps(doc.flight(other)["steps"])
            edits.redraw_box(box)
            assert now != before and now == json.dumps(doc.flight(other)["steps"])

    def test_pattern_settings_not_in_the_form_are_kept(self, doc, edits, flight):
        from hyplan.flight_patterns import racetrack
        from hyplan.planner.edits import pattern_settings
        heights = [9000.0, 10000.0, 11000.0]
        made = racetrack((36, -119), 0, 10_000, 50_000, n_legs=3, offset=5000, altitudes=heights)
        edits.add_steps(flight, [{"do": "pattern", "pattern": made.to_dict()}])

        def pattern():
            return doc.flights[0]["steps"][0]["pattern"]

        def change(name="", **values):
            edits.set_pattern(flight, 0, {**pattern_settings("racetrack", pattern()["params"]), **values}, name)

        change("Wall")
        assert pattern()["name"] == "Wall" and pattern()["params"]["altitudes_m"] == heights
        change(heading=45)
        assert pattern()["params"]["altitudes_m"] == heights and pattern()["params"]["heading"] == 45
        change(n_legs=4)
        assert len(pattern()["lines"]) == 4 and pattern()["name"] == "Wall"
        with pytest.raises(HyPlanValueError, match="no more than"):
            change(n_legs=1_000_000)

    def test_start_in_the_air(self, doc, edits):
        edits.add_place("D01", [36, -119])
        flight = edits.add_flight("M", "NASA_ER2", "D01", takeoff_time=TAKEOFF.isoformat())["flight"]
        edits.set_start(flight, {"heading": 90, "altitude_ft": 30_000})
        edits.set_flight(flight, {"start": "37, -119"})
        start = doc.flights[0]["start"]
        assert (start["latitude"], start["heading"], start["altitude_ft"]) == (37, 90, 30_000)
        with pytest.raises(HyPlanValueError, match="no airport"):
            edits.set_flight(flight, {"start": "D02"})

    def test_small_things(self, doc, edits, flight):
        box = self.box_then_points(edits, flight)
        edits.duplicate(flight, [0])
        assert "box" in doc.flights[0]["steps"][0] and "box" not in doc.flights[0]["steps"][1]
        edits.redraw_box(box)
        edits.add_steps(flight, [{"do": "waypoint", "at": "36.5, -119.2", "altitude_ft": "50,000", "heading": 350}])
        step = doc.flights[0]["steps"][-1]
        assert step["at"] == [36.5, -119.2] and step["altitude_ft"] == 50_000
        edits.rotate([f"s:{len(doc.flights[0]['steps']) - 1}:at"], 20, None, flight)
        assert step["heading"] == 10
        with pytest.raises(HyPlanValueError, match="no place 'ZZ'"):
            edits.find("offset(ZZ, 10, 90)")
        with pytest.raises(HyPlanValueError, match="color"):
            edits.set_flight(flight, {"color": '"><img>'})


def test_unknown_layer_setting_is_refused():
    planner = Planner()
    with pytest.raises(HyPlanValueError, match="height_ft"):
        planner.add_layer("weather", altitude_ft=5_000)
    assert planner.document.data["layers"] == []


def test_import_star_works_without_anywidget():
    code = ("import sys; sys.modules['anywidget'] = None\n"
            "from hyplan import *\nimport hyplan\n"
            "try: hyplan.Planner\n"
            "except ImportError as e: assert 'hyplan[planner]' in str(e)\n"
            "else: raise SystemExit('no error')")
    subprocess.run([sys.executable, "-c", code], check=True)
