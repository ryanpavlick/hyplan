"""Map layers and weather of the planner: odd files, the date line, and service times."""

import base64
import datetime
import io
import json

import numpy as np
import pytest
from shapely.geometry import box, shape

from hyplan import airspace
from hyplan.exceptions import HyPlanValueError
from hyplan.planner import layers, weather
from hyplan.planner.document import PlannerDocument
from hyplan.planner.layers import (
    View,
    draw,
    nearest_time,
    read_kml,
    read_labels,
    section_url,
    wms_contents,
)
from hyplan.planner.weather import map_picture, weather_data
from hyplan.units import ureg
from hyplan.winds import ConstantWindField

xr = pytest.importorskip("xarray")

UTC = datetime.timezone.utc
WHEN = datetime.datetime(2027, 6, 15, 17, 1, 1, tzinfo=UTC)


def held(name, data):
    return {"name": name, "data": base64.b64encode(data).decode()}


def drawn(kind, view=None, doc=None, **settings):
    return draw(doc or PlannerDocument(), {"kind": kind, "settings": settings}, view or View(when=WHEN.timestamp()))


def at(data, lat, lon, when=0.0, feet=0.0, name="t"):
    return float(data.sample(name, when, feet, np.array([float(lat)]), np.array([float(lon)]))[0])


# ----------------------------------------------------------------------
# Weather
# ----------------------------------------------------------------------

def grid(lats, lons, values=None, names=("lat", "lon"), **attrs):
    values = np.full((len(lats), len(lons)), 50.0) if values is None else values
    return xr.Dataset({"t": (names, values)}, coords={names[0]: (names[0], lats, attrs), names[1]: (names[1], lons, attrs)})


class TestGrids:
    def test_projected_grids_are_refused(self):
        lat, lon = np.meshgrid(np.linspace(30, 32, 6), np.linspace(-120, -117, 8), indexing="ij")
        rows = xr.Dataset({"t": (("y", "x"), lat)},
                          coords={"latitude": (("y", "x"), lat), "longitude": (("y", "x"), lon)})
        numbered = rows.assign_coords(y=np.arange(6), x=np.arange(8))
        meters = grid(np.arange(6) * 3000.0, np.arange(8) * 3000.0, names=("y", "x"))
        near = grid(np.arange(6.0), np.arange(8.0), names=("y", "x"), units="km")
        for data in (rows, numbered, meters, near):
            with pytest.raises(HyPlanValueError, match="projected grid"):
                weather_data(data)

    def test_y_and_x_in_degrees_still_work(self):
        data = weather_data(grid(np.arange(30.0, 35), np.arange(-120.0, -110), names=("y", "x")))
        assert at(data, 32, -115) == 50

    def test_latitudes_on_numbered_dimensions(self):
        data = xr.Dataset({"t": (("j", "i"), np.outer(np.arange(3.0), np.ones(4)))},
                          coords={"latitude": ("j", [30.0, 31, 32]), "longitude": ("i", [-120.0, -119, -118, -117])})
        assert at(weather_data(data), 31.5, -118) == pytest.approx(1.5)

    def test_region_across_the_date_line(self):
        lons = np.array([*range(170, 180), *range(-180, -169)], dtype=float)
        data = weather_data(grid(np.arange(30.0, 35), lons, np.tile(lons % 360, (5, 1))))
        for lon in (175, 179.5, 180, -175):
            assert at(data, 32, lon) == pytest.approx(lon % 360)
        for lon in (0, -100, 100):
            assert np.isnan(at(data, 32, lon))

    @pytest.mark.parametrize("lons", [np.arange(-180.0, 180, 10), np.arange(0.0, 360, 10), np.arange(0.0, 361, 10)])
    def test_global_grids_have_no_gap(self, lons):
        data = weather_data(grid(np.arange(-90.0, 91, 30), lons))
        assert data.lons[0] == lons[0]
        for lon in (-180, -175, -1, 0, 5, 179):
            assert at(data, 0, lon) == 50

    def test_forecast_steps(self):
        start = np.datetime64("2027-06-15T00", "ns")
        steps = np.arange(4) * np.timedelta64(6, "h")
        values = np.arange(4.0).reshape(4, 1, 1) * np.ones((4, 3, 3))
        data = weather_data(xr.Dataset({"t": (("step", "latitude", "longitude"), values)}, coords={
            "time": start, "step": steps.astype("timedelta64[ns]"), "valid_time": ("step", start + steps),
            "latitude": [32.0, 31, 30], "longitude": [-120.0, -119, -118]}))
        first = datetime.datetime(2027, 6, 15, tzinfo=UTC).timestamp()
        for k in range(4):
            assert at(data, 31, -119, first + k * 21600) == k

    def timed(self, times):
        return grid([30.0, 31], [-120.0, -119]).t.expand_dims(time=times).copy(
            data=np.arange(float(len(times))).reshape(-1, 1, 1) * np.ones((len(times), 2, 2))).to_dataset()

    def test_other_calendars(self):
        cftime = pytest.importorskip("cftime")
        data = weather_data(self.timed([cftime.DatetimeNoLeap(2027, 6, d) for d in (1, 2, 3)]))
        assert at(data, 30, -120, datetime.datetime(2027, 6, 2, 12, tzinfo=UTC).timestamp()) == pytest.approx(1.5)
        with pytest.raises(HyPlanValueError, match="cannot be read as dates"):
            weather_data(self.timed([cftime.Datetime360Day(2027, 2, d) for d in (28, 29, 30)]))

    def test_times_that_are_numbers_are_refused(self):
        with pytest.raises(HyPlanValueError, match="cannot be read as dates"):
            weather_data(self.timed([0.0, 6.0, 12.0]))
        with pytest.raises(HyPlanValueError, match="no values"):
            weather_data(self.timed([0.0, 6.0]).drop_vars("time"))
        assert at(weather_data(self.timed([0.0])), 30, -120) == 0

    def test_levels(self):
        def levels(at, units):
            data = grid([30.0, 31], [-120.0, -119]).t.expand_dims(lev=at).to_dataset()
            data.lev.attrs["units"] = units
            return weather_data(data).levels

        assert levels([50000.0, 100000.0], "Pa") == pytest.approx([500, 1000])
        assert levels([0.0, 5574.0], "m") == pytest.approx([500, 1013.25], rel=1e-3)
        with pytest.raises(HyPlanValueError, match="'layer'"):
            levels([1.0, 2.0], "layer")

    def test_first_member_is_announced(self, caplog):
        weather_data(grid([30.0, 31], [-120.0, -119]).expand_dims(member=3))
        assert "first entry of member" in caplog.text

    def test_missing_netcdf_reader(self, monkeypatch, tmp_path):
        monkeypatch.setattr(weather, "find_spec", lambda name: None)

        def refuse(source):
            raise ValueError("no engine")

        monkeypatch.setattr(xr, "open_dataset", refuse)
        with pytest.raises(HyPlanValueError, match=r"hyplan\[planner\]"):
            weather_data(tmp_path / "a.nc")


@pytest.mark.parametrize("winds", ["none", "barbs", "arrows", "streamlines"])
def test_constant_wind_on_a_map_past_the_poles(winds):
    made = map_picture(weather_data(ConstantWindField(20 * ureg.knot, 270)), {"winds": winds}, WHEN.timestamp(),
                       30_000, (-180, -100, 180, 100), "EPSG:4326", (400, 220))
    assert made.png[:4] == b"\x89PNG" and made.legend and not made.note


@pytest.mark.parametrize("settings", [{"low": 3}, {"high": 47}, {"high": 3}, {"low": 60}])
def test_one_color_limit_is_kept(settings):
    limits = weather._limits(np.linspace(5.0, 50, 100), settings)
    assert (np.diff(limits) > 0).all()
    assert limits[0 if "low" in settings else -1] == next(iter(settings.values()))


def test_color_limit_next_to_a_round_step():
    assert np.diff(weather._limits(np.linspace(0.0, 1, 99), {"low": "0.3"})).min() > 0.05


# ----------------------------------------------------------------------
# Your files
# ----------------------------------------------------------------------

def tiff(values, crs="EPSG:4326", corner=(-120.0, 36.0), step=0.1, colors=None, **more):
    rasterio = pytest.importorskip("rasterio")
    values = np.atleast_3d(values) if values.ndim == 2 else values
    values = np.moveaxis(values, -1, 0)
    with rasterio.MemoryFile() as memory:
        with memory.open(driver="GTiff", count=len(values), height=values.shape[1], width=values.shape[2],
                         dtype=values.dtype, crs=crs, transform=rasterio.transform.from_origin(*corner, step, step),
                         **more) as out:
            out.write(values)
            if colors:
                out.write_colormap(1, colors)
        return memory.read()


def pixels(made):
    image = pytest.importorskip("PIL.Image")
    return np.asarray(image.open(io.BytesIO(base64.b64decode(made["url"].split(",")[1]))))


class TestPictures:
    def test_palette(self):
        values = np.full((10, 10), 5, np.uint8)
        values[:, 5:] = 9
        seen = pixels(drawn("picture", file=held("chart.tif", tiff(values, colors={
            5: (255, 0, 0, 255), 9: (0, 0, 255, 255)}))))
        assert seen[5, 1].tolist() == [255, 0, 0, 255] and seen[5, 8].tolist() == [0, 0, 255, 255]

    @pytest.mark.parametrize("values", [
        np.full((400, 400, 3), 200, np.uint8), np.full((400, 400), 200, np.float32),
        np.full((400, 400, 2), 200, np.float32)])
    def test_corners_of_turned_files_are_clear(self, values):
        seen = pixels(drawn("picture", file=held("utm.tif", tiff(values, "EPSG:32611", (100_000.0, 4_200_000.0), 1000.0))))
        assert [seen[y, x, 3] for y in (0, -1) for x in (0, -1)].count(0) >= 3
        assert seen[seen.shape[0] // 2, seen.shape[1] // 2, 3] == 255
        # No zeros from outside the file remain in what is shown.
        assert len(np.unique(seen[seen[..., 3] > 0], axis=0)) == 1

    def test_nodata_stays_clear(self):
        values = np.full((10, 10), 200, np.uint8)
        values[:5] = 0
        seen = pixels(drawn("picture", file=held("a.tif", tiff(values, nodata=0))))
        assert seen[1, 5, 3] == 0 and seen[8, 5].tolist() == [200, 200, 200, 255]

    @pytest.mark.parametrize("drawn_in, scale", [
        ("latitude and longitude", 1.0), ("Web Mercator", np.pi / 180 * 6378137.0)])
    def test_across_the_date_line(self, drawn_in, scale):
        made = drawn("picture", link="https://example.com/a.png", region="Central Pacific", drawn_in=drawn_in)
        # The page draws the part past 180 on the other side as well, so it is sent once.
        assert made["type"] == "picture"
        assert np.array(made["extent"][::2]) / scale == pytest.approx(np.array([167.75, 233.36]))
        west = drawn("picture", link="https://example.com/a.png", south=0, west=-190, north=9, east=-170,
                     drawn_in=drawn_in)
        assert np.array(west["extent"][::2]) / scale == pytest.approx(np.array([170, 190]))

    def test_other_pictures_keep_their_edges(self):
        made = drawn("picture", link="https://example.com/a.png", south=-80, west=-180, north=80, east=180)
        assert made["type"] == "picture" and made["extent"] == [-180, -80, 180, 80]


def overlay(west, east, more="", name="Radar"):
    return (f"<GroundOverlay><name>{name}</name><Icon><href>https://example.com/a.png</href></Icon><LatLonBox>"
            f"<north>40</north><south>30</south><east>{east}</east><west>{west}</west>{more}"
            "</LatLonBox></GroundOverlay>")


class TestShapes:
    def test_kml_picture_across_the_date_line(self):
        data = f"<kml><Document>{overlay(170, -170)}</Document></kml>".encode()
        _, (picture,) = read_kml(data)
        assert picture["extent"] == [170, 30, 190, 40]
        made = drawn("shapes", file=held("a.kml", data))
        assert [p["extent"] for p in made["pictures"]] == [[170, 30, 190, 40]]

    def test_turned_kml_pictures_are_named(self):
        quad = ("<GroundOverlay><name>Chart</name><Icon><href>https://example.com/b.png</href></Icon>"
                "<gx:LatLonQuad><coordinates>0,0 1,0 1,1 0,1</coordinates></gx:LatLonQuad></GroundOverlay>")
        data = ("<kml xmlns:gx='http://www.google.com/kml/ext/2.2'><Document>"
                + overlay(-120, -110, "<rotation>45</rotation>") + overlay(-100, -90, "<rotation> </rotation>")
                + quad + "</Document></kml>").encode()
        made = drawn("shapes", file=held("a.kml", data))
        assert [p["extent"] for p in made["pictures"]] == [[-100, 30, -90, 40]]
        assert "Radar, Chart" in made["note"]

    def test_geojson_collections(self):
        point = {"type": "Point", "coordinates": [-120, 35]}
        data = {"type": "GeometryCollection", "geometries": [
            point, {"type": "GeometryCollection", "geometries": [point]}]}
        made = drawn("shapes", file=held("a.geojson", json.dumps(data).encode()))
        assert [f["geometry"] for f in made["data"]["features"]] == [point, point]


class TestLabels:
    @pytest.mark.parametrize("text", [
        "\ufefflon,lat,name\n-80,35,A", '"name","lon","lat"\n"A","-80","35"', "lng,lat,name\n-80,35,A",
        "Longitude;Latitude;Name\n-80;35;A", "lon lat name\n-80 35 A", "name,lat,lon\nA,35,280",
        "A,-80,35", '"A","-80","35"', "-80 : 35 : A"])
    def test_longitude_first(self, text):
        ((name, where),) = read_labels(text)
        assert name == "A" and where == pytest.approx((35, -80))

    @pytest.mark.parametrize("text, name", [
        ("name\tlat\tlon\nA\t34 54.0N\t117 54.0W", "A"), ("name;lon;lat\nA;117 54.0W;34 54.0N", "A"),
        ("name\tlon\tlat\tid\n\t-117.9\t34.9\t7", ""), ("name lon lat\nLos Angeles -117.9 34.9", "Los Angeles"),
        ("lon lat name\n-117.9 34.9 Los Angeles", "Los Angeles")])
    def test_minutes_blank_names_and_names_with_spaces(self, text, name):
        assert read_labels(text) == [(name, pytest.approx((34.9, -117.9)))]

    def test_order_without_headings(self):
        for text in ("A,34.9,-117.9", "A,-117.9,34.9"):
            assert read_labels(text)[0][1] == pytest.approx((34.9, -117.9))
        assert read_labels("A,34.9,-117.9\nB,35,-80")[1][1] == pytest.approx((35, -80))

    @pytest.mark.parametrize("text", ["lat,lon\n-117.9,34.9", "A,-117.9,34.9\nB,34.9,-117.9", "34.9 : -117.9 : A"])
    def test_impossible_latitudes_are_refused(self, text):
        with pytest.raises(HyPlanValueError, match="order of the columns"):
            read_labels(text)

    def test_file_from_excel(self):
        made = drawn("labels", file=held("a.csv", "\ufefflon,lat,name\n-80,35,A".encode()))
        assert made["data"]["features"][0]["geometry"]["coordinates"] == [-80, 35]


# ----------------------------------------------------------------------
# Airspace, reach and map services
# ----------------------------------------------------------------------

def space(name, west, east):
    return airspace.Airspace(name, "TFR", 31, 0, 10_000, box(west, 51, east, 52))


class TestAirspace:
    spaces = (space("west", 177, 178), space("line", 179, 180), space("east", -178, -177))

    def fetch(self, *args, **_):
        bounds = args[-1]
        assert -180 <= bounds[0] < bounds[2] <= 180
        return [a for a in TestAirspace.spaces if a.geometry.intersects(box(*bounds))]

    @pytest.mark.parametrize("bounds, names", [
        ((175, 50, -175, 55), {"west", "line", "east"}), ((180, 50, -175, 55), {"east"}),
        ((-179, 50, -170, 55), {"east"}), ((170, 50, 179, 55), {"west", "line"})])
    def test_both_sides_of_the_date_line(self, monkeypatch, bounds, names):
        monkeypatch.setenv("OPENAIP_API_KEY", "x")
        monkeypatch.setattr(airspace.FAATFRClient, "fetch_tfrs", self.fetch)
        monkeypatch.setattr(airspace.OpenAIPClient, "fetch_airspaces", self.fetch)
        layers._us_airspace.cache_clear()
        view = View(when=WHEN.timestamp(), bounds=bounds)
        for made in (drawn("us_airspace", view, show=["Temporary restrictions"]), drawn("openaip", view)):
            labels = [f["properties"]["label"] for f in made["data"]["features"]]
            assert set(labels) == names
            assert bounds[2] > 0 or len(labels) == len(names)  # once each
        layers._us_airspace.cache_clear()

    def test_flights_that_go_west_past_the_date_line(self):
        found = layers._each_side(self.fetch, (-184.0, 50.0, -174.0, 55.0))
        assert {a.name for a in found} == {"west", "line", "east"}

    def test_restrictions_are_asked_for_by_the_clock(self, monkeypatch):
        asked = []
        monkeypatch.setattr(layers, "_us_airspace", lambda *a: asked.append(a) or [])
        drawn("us_airspace", View(when=0.0, bounds=(-120, 30, -110, 40)), show=["Special use", "Temporary restrictions"])
        assert asked[0][2] == 0 and asked[1][2] > 400_000


def flight(**wind):
    doc = PlannerDocument()
    from hyplan.planner.edits import Edits

    made = Edits(doc).add_flight("High", "NASA_ER2", "34.9, -117.9", takeoff_time=WHEN.isoformat(), altitude_ft=60_000)
    doc.flight(made["flight"])["wind"] = wind
    return doc, made["flight"]


def test_reach_uses_the_constant_wind():
    def bounds(wind, winds=None):
        doc, name = flight(**wind)
        doc.winds.update(winds or {})
        made = drawn("reach", View(when=WHEN.timestamp(), flight=name), doc, hours="2", trip="one way")
        return np.array(shape(made["data"]["features"][0]["geometry"]).bounds), made["note"]

    still, _ = bounds({"kind": "still"})
    constant, _ = bounds({"kind": "constant", "speed_kt": 100, "from_deg": 270})
    source, _ = bounds({"kind": "source", "source": "w"}, {"w": ConstantWindField(100 * ureg.knot, 270)})
    missing, note = bounds({"kind": "source", "source": "gone"})
    assert constant == pytest.approx(source)
    assert constant[0] > still[0] + 2 and constant[2] > still[2] + 2
    assert missing == pytest.approx(still) and "not loaded" in note


def test_reach_and_satellites_follow_the_time():
    for kind in ("reach", "satellites"):
        assert "time" in layers.LAYER_KINDS[kind].needs


@pytest.mark.parametrize("settings, expected", [
    ({"time": "2027-06-15T12:00:00Z"}, "2027-06-15T12:00:00Z"), ({}, "2027-06-15T12:00:00Z"),
    ({"times": ""}, "2027-06-15T17:01:01Z"), ({"more": "TIME=2027-06-16"}, "2027-06-16")])
def test_section_and_map_ask_for_the_same_time(monkeypatch, settings, expected):
    from types import SimpleNamespace
    from urllib.parse import parse_qs, urlsplit

    doc = PlannerDocument()
    knots = np.array([[0.0, 34, -118, 0], [60.0, 35, -118, 0]])
    monkeypatch.setattr(doc, "flown", lambda f: SimpleNamespace(flight=SimpleNamespace(_knots=knots)))
    settings = {"url": "https://example.com/wms", "layer": "x",
                "times": "2027-06-15T12:00:00Z,2027-06-15T18:00:00Z", **settings}
    view = View(when=WHEN.timestamp(), flight="f")
    assert parse_qs(urlsplit(section_url(doc, settings, view)).query)["TIME"] == [expected]
    assert drawn("wms", view, **settings)["params"].get("TIME", "2027-06-15T17:01:01Z") == expected


@pytest.mark.parametrize("times, expected", [
    ("2026-01-01/2027-12-01/P1M", "2027-06-01"), ("2026-01-31/2027-12-01/P1M", "2027-05-31"),
    ("2026-01/2027-12/P1M", "2027-06"), ("2026-01-20/2027-12-20/P3M", "2027-04-20"),
    ("2000-01-01/2030-01-01/P1Y", "2027-01-01"), ("2026-01-01/2027-12-01/P1W", "2027-06-10"),
    ("2026-01-01/2027-12-01/P7D", "2027-06-10"), ("2026-01-01/2027-03-15/P1M", "2027-03-01"),
    ("2028-01-01/2028-12-01/P1M", "2028-01-01"), ("2027-01-01/2027-12-31/PT6H", "2027-06-15T12:00:00Z"),
    ("2026-12-31T00:00Z/2027-12-31T00:00Z/PT6H", "2027-06-15T12:00:00Z")])
def test_nearest_time(times, expected):
    assert nearest_time(times, WHEN) == expected


def test_times_up_to_now():
    today = datetime.datetime.now(UTC)
    assert nearest_time("2020-01-01/current/P1D", today + datetime.timedelta(days=30)) >= f"{today:%Y-%m-%d}"


def test_layers_inherit_times_and_styles(monkeypatch):
    monkeypatch.setattr(layers, "_capabilities", lambda url, now: b"""<WMS_Capabilities><Capability><Layer>
        <Title>All</Title><Style><Name>red</Name></Style><Dimension name="time" default="b">a,b</Dimension>
        <Dimension name="elevation">1,2</Dimension><Layer><Name>one</Name></Layer>
        <Layer><Name>two</Name><Style><Name>blue</Name></Style><Dimension name="elevation">3</Dimension></Layer>
        </Layer></Capability></WMS_Capabilities>""")
    one, two = wms_contents("https://example.com/wms")
    assert (one["times"], one["time"], one["styles"]) == ("a,b", "b", ["red"])
    assert (two["times"], two["time"], two["styles"]) == ("a,b", "b", ["red", "blue"])
    assert one["dimensions"]["elevation"]["values"] == "1,2" and two["dimensions"]["elevation"]["values"] == "3"
