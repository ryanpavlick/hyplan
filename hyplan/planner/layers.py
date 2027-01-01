"""Map layers of the planner.

A layer is drawn from its settings, and for some kinds from the time, the
flight or the part of the map in view.  :func:`draw` returns what the browser
shows: shapes as GeoJSON, pictures, or a web map service to ask directly.
"""

from __future__ import annotations

import base64
import calendar
import csv
import datetime
import io
import json
import math
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files as package_files
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit
from xml.etree import ElementTree

import numpy as np
import requests
from shapely.geometry import LineString, box, mapping, shape
from shapely.ops import unary_union

from ..airports import Airport
from ..exceptions import HyPlanError, HyPlanValueError
from ..geometry import transform_geometry
from ..instruments import SENSOR_REGISTRY
from ..script import LatLon, _offset, _wrap
from ..units import ureg
from ..waypoint import Waypoint
from .document import PlannerDocument
from .edits import Edits, parse_position, read_positions
from .files import swaths_of
from .weather import FILLS, PALETTES, WINDS, WeatherData, map_picture, slice_picture

__all__ = ["LAYER_KINDS", "View", "draw", "wms_contents"]

_NMI = 1852.0
_AGENT = {"User-Agent": "HyPlan flight planner"}
_EARTH_KM, _GEO_KM = 6371.0, 42164.0


@dataclass
class View:
    """What the browser is looking at."""

    when: float
    """Seconds since 1970, from the time slider."""
    bounds: tuple[float, float, float, float] = (-180.0, -85.0, 180.0, 85.0)
    """West, south, east and north in degrees; west may be above east."""
    extent: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    """Edges in the map's projection."""
    crs: str = "EPSG:3857"
    size: tuple[int, int] = (800, 500)
    flight: str | None = None
    weather: dict[str, WeatherData] = field(default_factory=dict)

    @property
    def time(self) -> datetime.datetime:
        return datetime.datetime.fromtimestamp(self.when, datetime.timezone.utc)

    def area(self, step: float = 5.0, widest: float = 60.0) -> tuple[float, float, float, float]:
        """The view widened to whole steps, so that small moves need no new data."""
        west, south, east, north = self.bounds
        if east < west:
            east += 360.0
        if east - west > widest or north - south > widest:
            raise HyPlanValueError("Zoom in to see this layer.")
        return (math.floor(west / step) * step, max(-90.0, math.floor(south / step) * step),
                math.ceil(east / step) * step, min(90.0, math.ceil(north / step) * step))


@dataclass(frozen=True)
class LayerKind:
    """A kind of layer, with the form for its settings."""

    label: str
    group: str
    draw: Callable[[PlannerDocument, dict[str, Any], View], dict[str, Any]]
    settings: tuple[dict[str, Any], ...] = ()
    needs: tuple[str, ...] = ()
    """What it is drawn again for: ``time``, ``view``, ``flight``, ``places``."""
    help: str = ""


def _s(key: str, label: str, kind: str, default: Any = None, **more: Any) -> dict[str, Any]:
    return {"key": key, "label": label, "kind": kind, "default": default, **more}


def _shape(geometry: Any, **style: Any) -> dict[str, Any]:
    return {"type": "Feature", "properties": style,
            "geometry": geometry if isinstance(geometry, dict) else mapping(geometry)}


def _shapes(features: list[dict[str, Any]], note: str = "", **more: Any) -> dict[str, Any]:
    return {"type": "shapes", "note": note, **more,
            "data": {"type": "FeatureCollection", "features": features}}


def _point(lat: float, lon: float) -> dict[str, Any]:
    return {"type": "Point", "coordinates": [round(_wrap(lon), 5), round(lat, 5)]}


def _track(points: list[LatLon]) -> dict[str, Any]:
    """A line through positions, cut where it crosses the date line."""
    parts: list[list[list[float]]] = [[]]
    before: LatLon | None = None
    for lat, lon in points:
        lon = _wrap(lon)
        if before is not None and abs(lon - before[1]) > 180.0:
            edge = math.copysign(180.0, before[1])
            far = lon + 2 * edge
            share = (edge - before[1]) / (far - before[1]) if far != before[1] else 0.0
            at = before[0] + share * (lat - before[0])
            parts[-1].append([edge, at])
            parts.append([[-edge, at]])
        parts[-1].append([round(lon, 5), round(lat, 5)])
        before = (lat, lon)
    return {"type": "MultiLineString", "coordinates": [p for p in parts if len(p) > 1]}


def _circle(center: LatLon, meters: float, count: int = 180) -> list[LatLon]:
    return [_offset(center, meters, 360.0 * i / count) for i in range(count + 1)]


def _picture(png: bytes, extent: Any, crs: str, **more: Any) -> dict[str, Any]:
    return {"type": "picture", "url": "data:image/png;base64," + base64.b64encode(png).decode(),
            "extent": list(extent), "crs": crs, **more}


def _number(settings: dict[str, Any], key: str, default: float) -> float:
    value = settings.get(key)
    try:
        return default if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        raise HyPlanValueError(f"{key.replace('_', ' ')}: {value!r} is not a number.") from None


# ----------------------------------------------------------------------
# Airspace and routes
# ----------------------------------------------------------------------

_US = {"Special use": "sua", "Class B, C and D": "class", "Special flight rules": "sfra",
       "Temporary restrictions": "tfr"}
_LOOK = {"PROHIBITED": "#a3123a", "RESTRICTED": "#a3123a", "DANGER": "#a3123a", "TFR": "#a3123a",
         "WARNING": "#a3123a", "MOA": "#8a4fc7", "ALERT": "#8a4fc7", "FIR": "#55626e"}


def _airspace_shapes(found: list[Any], view: View, settings: dict[str, Any]) -> dict[str, Any]:
    from ..airspace import filter_by_schedule

    if settings.get("active"):
        found = filter_by_schedule(found, view.time)
    low, high = _number(settings, "low_ft", 0.0), _number(settings, "high_ft", 1e6)
    features = []
    for a in found:
        if not (a.floor_ft <= high and (a.ceiling_unlimited or a.ceiling_ft >= low)):
            continue
        kind = str(a.airspace_class).upper()
        color = next((c for k, c in _LOOK.items() if k in kind), "#1a56b0")
        top = "unlimited" if a.ceiling_unlimited else f"{a.ceiling_ft:,.0f} ft"
        features.append(_shape(
            a.geometry.simplify(0.002), stroke=color, fill=color + ("00" if kind == "FIR" else "22"),
            dash=[6, 4], label=a.name,
            title=f"{a.name}, {a.airspace_class}, {a.floor_ft:,.0f} ft to {top}"
                  + (f", {a.schedule}" if a.schedule else "")))
    return _shapes(features, "" if features else "None in view.")


def _each_side(
    fetch: Callable[[tuple[float, float, float, float]], list[Any]], area: tuple[float, float, float, float],
) -> list[Any]:
    """Airspace in an area that may reach past 180 or -180, where services have no data."""
    west, south, east, north = area
    if west < -180.0:
        west, east = west + 360.0, east + 360.0
    if east <= 180.0:
        return fetch((west, south, east, north))
    sides = [(-180.0, south, min(180.0, east - 360.0), north)]
    if west < 180.0:
        sides.insert(0, (west, south, 180.0, north))
    found = {}
    for a in (a for side in sides for a in fetch(side)):
        found[a.name, a.airspace_class, a.floor_ft, a.ceiling_ft, a.geometry.wkb] = a
    return list(found.values())


@lru_cache(maxsize=32)
def _us_airspace(kind: str, area: tuple[float, float, float, float], hour: int) -> list[Any]:
    from ..airspace import FAATFRClient, NASRAirspaceSource

    if kind == "tfr":
        return _each_side(FAATFRClient().fetch_tfrs, area)
    source = NASRAirspaceSource()
    fetch: Callable[..., list[Any]] = {
        "sua": source.fetch_airspaces, "class": source.fetch_class_airspace,
        "sfra": source.fetch_sfras}[kind]
    return _each_side(fetch, area)


def _draw_us_airspace(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    found: list[Any] = []
    hour = int(datetime.datetime.now().timestamp() // 3600)  # restrictions change during the day
    for name in settings.get("show") or ["Special use"]:
        kind = _US[name]
        found += _us_airspace(kind, view.area(), hour if kind == "tfr" else 0)
    return _airspace_shapes(found, view, settings)


def _draw_openaip(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    import os

    from ..airspace import OpenAIPClient

    if not os.environ.get("OPENAIP_API_KEY"):
        raise HyPlanValueError(
            "OpenAIP needs a free key. Get one at openaip.net and set OPENAIP_API_KEY.")
    client, country = OpenAIPClient(), str(settings.get("country") or "").upper() or None
    found = _each_side(lambda side: client.fetch_airspaces(side, country=country), view.area())
    if settings.get("only") == "flight information regions":
        found = [a for a in found if "FIR" in str(a.airspace_class).upper()]
    return _airspace_shapes(found, view, settings)


def _draw_ocean_tracks(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    from ..airspace import FlightPlanDBClient

    client = FlightPlanDBClient()
    which = settings.get("ocean") or "both"
    tracks = [*(client.fetch_nats() if which != "Pacific" else []),
              *(client.fetch_pacots() if which != "North Atlantic" else [])]
    features = []
    for track in tracks:
        points = [(w[1], w[0]) for w in track.waypoints]
        if len(points) < 2:
            continue
        features.append(_shape(_track(points), stroke="#0f6e77", width=1.5))
        features.append(_shape(_point(*points[0]), label=str(track.ident), color="#0f6e77", radius=2))
    return _shapes(features, "" if features else "No tracks are published now.")


# ----------------------------------------------------------------------
# Satellites, sun and distances
# ----------------------------------------------------------------------

def _period(doc: PlannerDocument, view: View, hours: float) -> tuple[datetime.datetime, datetime.datetime]:
    """The flight's time, or the slider's if there is none, and some hours on each side."""
    begin = end = view.time
    flown = doc.flown(view.flight).flight if view.flight else None
    if flown is not None:
        begin, end = flown.takeoff_time, flown.landing_time
    more = datetime.timedelta(hours=hours)
    return begin - more, end + more


def _draw_satellites(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    from ..satellites import (
        compute_ground_track,
        compute_swath_footprint,
        get_satellite,
    )

    names = settings.get("satellites") or []
    if not names:
        raise HyPlanValueError("Choose one or more satellites.")
    begin, end = _period(doc, view, _number(settings, "hours", 1.0))
    if end - begin > datetime.timedelta(days=3):
        raise HyPlanValueError("Show at most three days of satellite tracks.")
    features = []
    for n, name in enumerate(names):
        color = ("#8a4fc7", "#0f6e77", "#b8860b", "#c2356b", "#1f6fd0", "#55626e")[n % 6]
        track = compute_ground_track(name, begin, end, time_step_s=20.0)
        points = list(zip(track["latitude"], track["longitude"], strict=True))
        if settings.get("swath") and get_satellite(name).swath_width_km:
            for swath in compute_swath_footprint(track).geometry:
                features.append(_shape(swath, fill=color + "26", stroke=color + "66"))
        features.append(_shape(_track(points), stroke=color, width=1.5))
        for k in range(0, len(points), 9):  # every three minutes
            when = track["timestamp"].iloc[k]
            features.append(_shape(_point(*points[k]), color=color, radius=2,
                                   label=f"{name} {when:%H:%M}" if k % 18 == 0 else f"{when:%H:%M}"))
    return _shapes(features)


def _subsolar(when: datetime.datetime) -> LatLon:
    from ..sun import sunpos

    zeros = np.zeros(1)
    out = sunpos(when.replace(microsecond=0), zeros, zeros)
    azimuth, zenith = (float(np.ravel(v)[0]) for v in out[:2])
    # Distance on a sphere: exact enough to draw, and the same as the sun routine.
    a, z = math.radians(azimuth), math.radians(zenith)
    lat = math.asin(math.sin(z) * math.cos(a))
    return math.degrees(lat), math.degrees(math.atan2(math.sin(a) * math.sin(z), math.cos(z)))


def _ring(center: LatLon, degrees: float, count: int = 240) -> list[LatLon]:
    """Points a central angle away, on a sphere."""
    lat, lon, r = (math.radians(v) for v in (*center, degrees))
    out = []
    for k in range(count + 1):
        b = 2 * math.pi * k / count
        up = math.asin(math.sin(lat) * math.cos(r) + math.cos(lat) * math.sin(r) * math.cos(b))
        east = lon + math.atan2(math.sin(b) * math.sin(r) * math.cos(lat),
                                math.cos(r) - math.sin(lat) * math.sin(up))
        out.append((math.degrees(up), _wrap(math.degrees(east))))
    return out


def _draw_night(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    lat, lon = _subsolar(view.time)
    tilt = math.radians(lat if abs(lat) > 0.05 else math.copysign(0.05, lat or 1.0))
    edge = [(x, math.degrees(math.atan(-math.cos(math.radians(x - lon)) / math.tan(tilt))))
            for x in np.linspace(-180.0, 180.0, 361)]
    pole = -90.0 if tilt > 0 else 90.0
    night = {"type": "Polygon", "coordinates": [
        [*([float(x), y] for x, y in edge), [180.0, pole], [-180.0, pole], [-180.0, edge[0][1]]]]}
    features = [_shape(night, fill="#17212b55", stroke="#17212b"),
                _shape(_point(lat, lon), label="Sun overhead", color="#b8860b", radius=5)]
    for angle in settings.get("angles") or []:
        ring = _ring((lat, lon), 90.0 - float(angle))
        features.append(_shape(_track(ring), stroke="#b8860b", dash=[4, 4]))
        features.append(_shape(_point(*ring[0]), label=f"{float(angle):g}°", color="#b8860b", radius=1))
    return _shapes(features)


def _draw_rings(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    center = _place(doc, settings.get("center"), view)
    spacing = _number(settings, "spacing_nmi", 100.0)
    count = int(_number(settings, "count", 5))
    if spacing <= 0 or not 0 < count <= 50 or spacing * count > 10_000:
        raise HyPlanValueError("Give up to 50 rings, out to at most 10,000 nmi.")
    features = []
    for k in range(1, count + 1):
        features.append(_shape(_track(_circle(center, k * spacing * _NMI)), stroke="#55626e", width=1))
        features.append(_shape(_point(*_offset(center, k * spacing * _NMI, 0.0)),
                               label=f"{k * spacing:g} nmi", color="#55626e", radius=1))
    every = _number(settings, "bearings", 30.0)
    if every > 0:
        for bearing in np.arange(0.0, 360.0, max(5.0, every)):
            line = [_offset(center, d, float(bearing)) for d in np.linspace(0, count * spacing * _NMI, 20)]
            features.append(_shape(_track(line), stroke="#55626e88", width=0.7))
            features.append(_shape(_point(*line[-1]), label=f"{bearing:03.0f}°", color="#55626e", radius=1))
    return _shapes(features)


def _place(doc: PlannerDocument, text: Any, view: View) -> LatLon:
    """A position; the flight's start if none is given."""
    if text:
        return Edits(doc).find(str(text))
    if view.flight:
        start = doc.script(doc.flight(view.flight)).start
        if start is not None:
            return start.latitude, start.longitude
    raise HyPlanValueError("Give a position or a place.")


def _draw_reach(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    from ..planning import compute_isochrone, isochrone_polygon
    from ..winds import ConstantWindField

    if not view.flight:
        raise HyPlanValueError("Add a flight first; the reach depends on the aircraft.")
    data = doc.flight(view.flight)
    aircraft = doc.aircraft(data["aircraft"])
    script = doc.script(data)
    start: Any = script.start
    if settings.get("center"):
        lat, lon = Edits(doc).find(str(settings["center"]))
        start = Waypoint(lat, lon, 0.0, (data["altitude_ft"] or 0.0) * ureg.foot, name="Start")
    if start is None:
        raise HyPlanValueError("The flight has no start.")
    one_way = settings.get("trip") == "one way"
    hours = [float(h) for h in re.findall(r"[\d.]+", str(settings.get("hours") or ""))]
    if not hours:
        if aircraft.endurance is None:
            raise HyPlanValueError("Give the hours; this aircraft's endurance is not known.")
        hours = [aircraft.endurance.m_as(ureg.hour)]
    notices: list[str] = []
    given = doc.wind(data, notices)
    wind = given.get("wind_source")
    if "wind_speed" in given:
        wind = ConstantWindField(given["wind_speed"], given["wind_direction"])
    features = []
    for h in sorted(hours[:8], reverse=True):
        reach = isochrone_polygon(compute_isochrone(
            aircraft, start, h * ureg.hour, wind_source=wind,
            start_time=view.time if wind is not None else None,
            mode="one_way" if one_way else "round_trip",
            on_station_time=_number(settings, "station_min", 0.0) * ureg.minute,
            reserve=_number(settings, "reserve_min", 0.0) * ureg.minute,
            azimuth_resolution_deg=10.0))
        features.append(_shape(reach, stroke="#0f8a5f", fill="#0f8a5f14"))
        corner = max(reach.exterior.coords if reach.geom_type == "Polygon"
                     else reach.geoms[0].exterior.coords, key=lambda c: c[1])
        features.append(_shape(_point(corner[1], corner[0]), label=f"{h:g} h", color="#0f8a5f", radius=1))
    return _shapes(features, " ".join(notices))


@lru_cache(maxsize=1)
def land() -> dict[str, Any]:
    """Natural Earth land and borders, 1:50 million, as GeoJSON."""
    text = package_files("hyplan.planner").joinpath("static/land.json").read_text(encoding="utf-8")
    return json.loads(text)  # type: ignore[no-any-return]


@lru_cache(maxsize=1)
def _land_parts() -> list[Any]:
    return [shape(f["geometry"]) for f in land()["features"] if f["properties"]["kind"] == "land"]


def _draw_coast_distance(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    import pyproj

    west, south, east, north = view.area()
    far = [float(d) for d in re.findall(r"[\d.]+", str(settings.get("nmi") or "12"))][:6]
    reach = max(far) / 60.0
    wide = reach / max(0.1, math.cos(math.radians(min(85.0, max(abs(south), abs(north))))))
    window = box(west - wide, max(-90.0, south - reach), east + wide, min(90.0, north + reach))
    near = [g.intersection(window) for g in _land_parts() for g in (
        g, transform_geometry(lambda x, y: (np.asarray(x) + 360.0, y), g),
        transform_geometry(lambda x, y: (np.asarray(x) - 360.0, y), g)) if g.intersects(window)]
    if not near:
        return _shapes([], "No coast in view.")
    local = pyproj.CRS.from_proj4(
        f"+proj=aeqd +lat_0={(south + north) / 2} +lon_0={(west + east) / 2} +datum=WGS84")
    there = pyproj.Transformer.from_crs("EPSG:4326", local, always_xy=True).transform
    back = pyproj.Transformer.from_crs(local, "EPSG:4326", always_xy=True).transform
    coast = unary_union([transform_geometry(there, g).buffer(0) for g in near])
    features = []
    for nmi in far:
        edge = transform_geometry(back, coast.buffer(nmi * _NMI).simplify(300.0).boundary)
        inner = edge.intersection(box(west, south, east, north).buffer(-1e-6))
        for line in getattr(inner, "geoms", [inner]):
            if isinstance(line, LineString) and len(line.coords) > 1:
                points = [(y, x) for x, y in line.coords]
                features.append(_shape(_track(points), stroke="#0f6e77", dash=[6, 4], width=1.2,
                                       title=f"{nmi:g} nmi from the coast"))
    return _shapes(features, f"{', '.join(f'{d:g}' for d in far)} nmi from the coast")


_GEO = {"GOES-East": -75.2, "GOES-West": -137.0, "Meteosat 0°": 0.0, "Meteosat Indian Ocean": 45.5,
        "Himawari": 140.7, "GEMS": 128.2, "TEMPO": -91.0}


def _draw_geostationary(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    features = []
    other = settings.get("longitude")
    spots = {n: _GEO[n] for n in settings.get("satellites") or [] if n in _GEO}
    if other not in (None, ""):
        spots[f"{float(other):g}°"] = float(other)
    if not spots:
        raise HyPlanValueError("Choose a satellite or give its longitude.")
    for name, lon in spots.items():
        features.append(_shape(_point(0.0, lon), label=name, color="#8a4fc7", radius=4))
        for angle in (float(a) for a in re.findall(r"[\d.]+", str(settings.get("angles") or "70"))):
            z = math.radians(min(angle, 90.0))
            away = math.degrees(z - math.asin(math.sin(z) * _EARTH_KM / _GEO_KM))
            ring = _ring((0.0, lon), away)
            features.append(_shape(_track(ring), stroke="#8a4fc7", dash=[6, 4]))
            features.append(_shape(_point(*ring[0]), label=f"{name}, {angle:g}°", color="#8a4fc7", radius=1))
    return _shapes(features)


def _draw_swaths(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    only = view.flight if settings.get("flights") == "this flight" else None
    features = []
    for swath in swaths_of(doc, only):
        color = doc.flight(swath["flight"])["color"]
        features.append(_shape(swath["polygon"], fill=color + "33", stroke=color + "aa", width=0.8))
    return _shapes(features, "" if features else "Choose a sensor in the flight's settings.")


def _draw_airports(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    from ..airports import find_nearest_airports

    west, south, east, north = view.area(1.0, 30.0)
    codes = find_nearest_airports((south + north) / 2, (west + east) / 2, 80)
    features = []
    for code in codes:
        airport = Airport(code)
        if south <= airport.latitude <= north:
            features.append(_shape(_point(airport.latitude, airport.longitude), label=code,
                                   title=str(getattr(airport, "name", "") or code),
                                   color="#17212b", radius=3))
    return _shapes(features, f"The {len(codes)} nearest to the middle of the map")


def _draw_aeronet(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    day = view.time.date()
    today = datetime.datetime.now(datetime.timezone.utc).date()
    note = ""
    if day >= today:
        day, note = today, "Latest measurements, not at the slider's time."
    begin = day - datetime.timedelta(days=1)
    rows = _aeronet(f"{begin:%Y-%m-%d}", f"{day:%Y-%m-%d}", int(datetime.datetime.now().timestamp() // 1800))
    west, south, east, north = view.bounds
    features = []
    for name, (lat, lon, aod, when) in rows.items():
        inside = west <= lon <= east if west <= east else lon >= west or lon <= east
        if inside and south <= lat <= north:
            shade = ("#fde0c5", "#f8a662", "#e0702a", "#a63d0a", "#5c1f05")[
                int(np.searchsorted([0.1, 0.25, 0.5, 1.0], aod))]
            features.append(_shape(_point(lat, lon), color=shade, radius=6, label=f"{aod:.2f}",
                                   title=f"{name}: optical depth {aod:.2f} at 500 nm, {when} UTC"))
    return _shapes(features, note or ("" if features else "No sites with data in view."), legend={
        "title": "AERONET optical depth, 500 nm", "limits": [0, 0.1, 0.25, 0.5, 1, 2],
        "colors": ["#fde0c5", "#f8a662", "#e0702a", "#a63d0a", "#5c1f05"]})


@lru_cache(maxsize=8)
def _aeronet(begin: str, end: str, fresh: int) -> dict[str, tuple[float, float, float, str]]:
    a, b = begin.split("-"), end.split("-")
    response = requests.get(
        "https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3", timeout=90, headers=_AGENT, params={
            "year": a[0], "month": a[1], "day": a[2], "year2": b[0], "month2": b[1], "day2": b[2],
            "AOD15": "1", "AVG": "10", "if_no_html": "1"})
    response.raise_for_status()
    lines = response.text.splitlines()
    top = next((i for i, line in enumerate(lines) if line.startswith("AERONET_Site,")), None)
    found: dict[str, tuple[float, float, float, str]] = {}
    for row in csv.DictReader(lines[top:]) if top is not None else []:
        try:
            aod = float(row["AOD_500nm"])
            lat, lon = (float(row[f"Site_{k}(Degrees)"]) for k in ("Latitude", "Longitude"))
            clock = f"{row['Date(dd:mm:yyyy)'].replace(':', '/')} {row['Time(hh:mm:ss)'][:5]}"
        except (KeyError, TypeError, ValueError):
            continue
        if aod >= 0:
            found[row["AERONET_Site"]] = (lat, lon, aod, clock)
    return found


# ----------------------------------------------------------------------
# Your files
# ----------------------------------------------------------------------

def _file(settings: dict[str, Any]) -> tuple[str, bytes]:
    held = settings.get("file")
    if not isinstance(held, dict) or "data" not in held:
        raise HyPlanValueError("Choose a file.")
    return str(held.get("name", "")), base64.b64decode(held["data"])


def _draw_labels(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    """Moving Lines labels (name, lon, lat), Goddard landmarks (lon : lat : name) or a table."""
    _, data = _file(settings)
    features = []
    for name, (lat, lon) in read_labels(data.decode("utf-8-sig", errors="replace")):
        features.append(_shape(_point(lat, lon), label=name, color="#17212b", radius=3))
    return _shapes(features, "" if features else "There are no positions in this file.")


def read_labels(text: str) -> list[tuple[str, LatLon]]:
    """Names and positions in any of the forms the planner knows.

    Raises:
        HyPlanValueError: If a latitude is beyond a pole.
    """
    text = text.removeprefix("\ufeff")  # written by Excel
    # A tab at the start is a blank first cell.
    rows = [line.strip(" \r\n") for line in text.splitlines() if line.strip() and line.strip()[0] not in "#;"]
    if not rows:
        return []

    def spot(lat: str, lon: str) -> LatLon:
        where = float(lat), float(lon)
        if abs(where[0]) > 90.0 or abs(where[1]) > 360.0:
            raise HyPlanValueError(
                f"{lat}, {lon} is not a latitude and longitude. Check the order of the columns.")
        return where[0], _wrap(where[1])

    if all(re.match(r"\s*[-+.\d]+\s*:\s*[-+.\d]+\s*:", row) for row in rows):
        return [(p[2].strip(), spot(p[1], p[0])) for p in (row.split(":") for row in rows)]
    if re.search(r"\blat", rows[0], re.IGNORECASE):
        mark = next((m for m in ",;\t" if m in rows[0]), " ")
        head, *table = csv.reader(rows, delimiter=mark, skipinitialspace=True)
        head = [c.strip().lower() for c in head]
        at = {k: next((i for i, c in enumerate(head) if c.startswith(starts)), None)
              for k, starts in (("lat", "lat"), ("lon", ("lon", "lng")))}
        y, x = at["lat"], at["lon"]
        # Names may have spaces, so read_positions does better without a mark.
        if y is not None and x is not None and (mark != " " or x < y):
            name = next((i for i, c in enumerate(head) if i not in (y, x)), None)
            out = []
            for cells in table:
                extra = len(cells) - len(head)
                if mark == " " and name is not None and extra > 0:  # a name of several words
                    cells[name:name + extra + 1] = [" ".join(cells[name:name + extra + 1])]
                if len(cells) <= max(y, x):
                    continue
                lat, lon = cells[y].strip(), cells[x].strip()
                try:
                    numbers = math.isfinite(float(lat)) and math.isfinite(float(lon))
                except ValueError:  # degrees and minutes
                    numbers = False
                where = spot(lat, lon) if numbers else (
                    parse_position(f"{lat}, {lon}") if "," not in lat + lon else None)
                if where is not None:
                    out.append((cells[name].strip() if name is not None and name < len(cells) else "", where))
            return out
    parts = [[c.strip() for c in row] for row in csv.reader(rows, skipinitialspace=True)]
    if all(len(p) >= 3 and re.fullmatch(r"[-+]?[\d.]+", p[1]) and re.fullmatch(r"[-+]?[\d.]+", p[2])
           for p in parts):
        # Longitude comes first, unless that cannot be.
        turned = any(abs(float(p[2])) > 90.0 for p in parts) and all(abs(float(p[1])) <= 90.0 for p in parts)
        return [(p[0], spot(p[1], p[2]) if turned else spot(p[2], p[1])) for p in parts]
    return [(name, spot) for name, spot, _ in read_positions(text)]


def _draw_shapes_file(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    name, data = _file(settings)
    ending = name.lower().rsplit(".", 1)[-1]
    notes: list[str] = []
    if ending in ("kml", "kmz"):
        features, pictures = read_kml(data, notes)
    elif ending in ("json", "geojson"):
        content = json.loads(data)
        found = content.get("features", [content if content.get("type") == "Feature" else {
            "type": "Feature", "properties": {}, "geometry": content}])
        features, pictures = [_shape(
            g, label=str((f.get("properties") or {}).get("name") or ""),
            stroke="#c2356b", fill="#c2356b1a") for f in found if f.get("geometry")
            for g in _flat(f["geometry"])], []
    elif ending == "zip":
        import geopandas as gpd

        table = gpd.read_file(io.BytesIO(data)).to_crs("EPSG:4326")
        label = next((c for c in table.columns if c.lower() in ("name", "label", "id")), None)
        features, pictures = [_shape(
            g, label=str(table[label].iloc[i]) if label else "", stroke="#c2356b", fill="#c2356b1a")
            for i, g in enumerate(table.geometry) if g is not None], []
    else:
        raise HyPlanValueError("Use a KML, KMZ, GeoJSON or zipped shapefile.")
    if not (features or pictures or notes):
        notes.append("There is nothing to draw in this file.")
    return _shapes(features, " ".join(notes), pictures=[_from_west(p) for p in pictures])


def _flat(geometry: dict[str, Any]) -> list[dict[str, Any]]:
    """A GeoJSON geometry, or those in a collection."""
    if geometry.get("type") != "GeometryCollection":
        return [geometry]
    return [g for part in geometry.get("geometries") or [] for g in _flat(part)]


def _from_west(picture: dict[str, Any]) -> dict[str, Any]:
    """A picture with its west edge at or above -180.

    The page draws one whose east edge is then past 180 on both sides of the map.
    """
    world = 360.0 if picture["crs"] == "EPSG:4326" else 2 * math.pi * 6378137.0
    west, south, east, north = picture["extent"]
    if west >= -world / 2 - world * 1e-6:
        return picture
    return {**picture, "extent": [west + world, south, east + world, north]}


def read_kml(
    data: bytes, notices: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Shapes and pictures in a KML or KMZ file.

    Turned pictures are left out; *notices* gets a message that says so.
    """
    inside: dict[str, bytes] = {}
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(i.file_size for i in archive.infolist()) > 300_000_000:
                raise HyPlanValueError("This KMZ file is too large.")
            inside = {i.filename: archive.read(i) for i in archive.infolist() if not i.is_dir()}
        data = next((d for n, d in inside.items() if n.lower().endswith(".kml")), b"")
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise HyPlanValueError("This KML file has content that HyPlan does not read.")
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError as e:
        raise HyPlanValueError(f"This is not a readable KML file: {e}") from None
    for node in root.iter():
        node.tag = node.tag.rpartition("}")[2]

    def rgba(text: str | None) -> str | None:
        text = (text or "").strip().lstrip("#")
        return f"#{text[6:8]}{text[4:6]}{text[2:4]}{text[0:2]}" if re.fullmatch(
            r"[0-9a-fA-F]{8}", text) else None

    def style(node: Any) -> dict[str, Any]:
        return {k: v for k, v in (
            ("stroke", rgba(node.findtext("LineStyle/color"))),
            ("fill", rgba(node.findtext("PolyStyle/color")) if node.findtext(
                "PolyStyle/fill") != "0" else "#00000000"),
            ("width", node.findtext("LineStyle/width"))) if v}

    styles = {"#" + s.get("id", ""): style(s) for s in root.iter("Style")}
    for m in root.iter("StyleMap"):
        pair = next((p for p in m.iter("Pair") if p.findtext("key") == "normal"), None)
        if pair is not None:
            styles["#" + m.get("id", "")] = styles.get((pair.findtext("styleUrl") or "").strip(), {})

    def spots(node: Any) -> list[list[float]]:
        return [[float(v) for v in c.split(",")[:2]] for c in re.sub(
            r"\s*,\s*", ",", node.findtext(".//coordinates") or "").split()]

    features = []
    for mark in root.iter("Placemark"):
        look = {"stroke": "#c2356b", "fill": "#c2356b1a",
                **styles.get((mark.findtext("styleUrl") or "").strip(), {})}
        if mark.find("Style") is not None:
            look.update(style(mark.find("Style")))
        look["width"] = min(6.0, max(0.5, float(look.get("width") or 1.5)))
        label = (mark.findtext("name") or "").strip()
        for node in mark.iter():
            geometry: dict[str, Any] | None = None
            if node.tag == "Point" and spots(node):
                geometry = {"type": "Point", "coordinates": spots(node)[0]}
            elif node.tag == "LineString" and len(spots(node)) > 1:
                geometry = _track([(lat, lon) for lon, lat in spots(node)])
            elif node.tag == "Track":
                points = [[float(v) for v in (c.text or "").split()[:2]] for c in node.iter("coord")]
                geometry = _track([(lat, lon) for lon, lat in points])
            elif node.tag == "Polygon" and node.find("outerBoundaryIs") is not None:
                rings = [spots(node.find("outerBoundaryIs")),
                         *(spots(i) for i in node.iter("innerBoundaryIs"))]
                geometry = {"type": "Polygon", "coordinates": rings}
            if geometry is not None:
                features.append(_shape(geometry, label=label, radius=3, color=look["stroke"], **look))
    pictures, turned = [], []
    for overlay in root.iter("GroundOverlay"):
        sides = [overlay.findtext(f"LatLonBox/{k}") for k in ("west", "south", "east", "north")]
        link = (overlay.findtext("Icon/href") or "").strip()
        if overlay.find("LatLonQuad") is not None or abs(
                float((overlay.findtext("LatLonBox/rotation") or "").strip() or 0.0)) > 0.01:
            turned.append((overlay.findtext("name") or "").strip() or "no name")
            continue
        if None in sides or not link:
            continue
        if link in inside:
            link = _data_url(link, inside[link])
        if link.startswith(("https://", "http://", "data:")):
            west, south, east, north = (float(s) for s in sides if s is not None)
            pictures.append({"type": "picture", "url": link, "crs": "EPSG:4326",
                             "extent": [west, south, east + 360.0 if east < west else east, north]})
    if turned and notices is not None:
        notices.append(f"Turned pictures are not drawn: {', '.join(turned)}. Use a GeoTIFF instead.")
    return features, pictures


def _data_url(name: str, data: bytes) -> str:
    kind = {"jpg": "jpeg", "jpeg": "jpeg", "gif": "gif", "webp": "webp"}.get(
        name.lower().rsplit(".", 1)[-1], "png")
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


#: Edges of Tropical Tidbits forecast maps: south, west, north, east.
REGIONS = {
    "Continental US": (18.94, -130.38, 57.54, -59.35), "Eastern US": (21.25, -106.64, 51.73, -57.46),
    "North-central US": (35.61, -105.95, 51.94, -76.48), "South-central US": (24.53, -111.95, 43.06, -83.53),
    "Northeast US": (34.65, -87.84, 48.83, -62.72), "Southeast US": (21.51, -99.08, 41.20, -67.36),
    "Northwest US": (37.55, -136.31, 56.20, -98.08), "Southwest US": (27.52, -132.12, 46.20, -99.32),
    "Western US": (24.29, -136.69, 51.78, -87.48), "North Atlantic": (-1.83, -113.85, 69.60, 5.10),
    "Western Atlantic": (3.97, -107.04, 42.52, -46.95), "Tropical Atlantic": (3.80, -77.23, 42.76, -11.63),
    "Western Pacific": (-1.85, 85.88, 69.64, -153.85), "Central Pacific": (-1.15, 167.75, 37.83, -126.64),
    "Eastern Pacific": (-1.15, -142.25, 37.90, -76.64)}


def _draw_picture(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    return _from_west(_read_picture(settings))


def _read_picture(settings: dict[str, Any]) -> dict[str, Any]:
    link = str(settings.get("link") or "").strip()
    if link:
        if urlsplit(link).scheme not in ("https", "http"):
            raise HyPlanValueError("The link must start with https:// or http://.")
        url = link
    else:
        name, data = _file(settings)
        if name.lower().endswith((".tif", ".tiff")):
            return _geotiff(data)
        url = _data_url(name, data)
    edges = REGIONS.get(str(settings.get("region")))
    if edges is None:
        given = [settings.get(k) for k in ("south", "west", "north", "east")]
        if any(v in (None, "") for v in given):
            raise HyPlanValueError("Give the south, west, north and east edges of the picture.")
        edges = tuple(float(v) for v in given)  # type: ignore[arg-type,assignment]
    south, west, north, east = edges  # type: ignore[misc]
    if east < west:
        east += 360.0
    if not -90 <= south < north <= 90:
        raise HyPlanValueError("The north edge must be above the south edge.")
    flat = settings.get("drawn_in") == "Web Mercator"
    if flat:
        def up(lat: float) -> float:
            return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * 6378137.0
        across = math.pi / 180 * 6378137.0
        return {"type": "picture", "url": url, "crs": "EPSG:3857",
                "extent": [west * across, up(south), east * across, up(north)]}
    return {"type": "picture", "url": url, "extent": [west, south, east, north], "crs": "EPSG:4326"}


def _geotiff(data: bytes) -> dict[str, Any]:
    import rasterio
    from PIL import Image
    from rasterio.enums import ColorInterp
    from rasterio.vrt import WarpedVRT

    with rasterio.MemoryFile(data) as memory, memory.open() as raw:
        if raw.crs is None:
            raise HyPlanValueError("This GeoTIFF does not say where it is.")
        clear = ColorInterp.alpha in raw.colorinterp
        colors = raw.colormap(1) if raw.colorinterp[0] == ColorInterp.palette else None
        bands = [1, 2, 3] if raw.count - clear >= 3 and colors is None else [1]
        # Turned files have empty corners; an alpha band tells them from the picture.
        with WarpedVRT(raw, crs="EPSG:4326", add_alpha=not clear and raw.nodata is None) as source:
            scale = max(1.0, max(source.width, source.height) / 2000)
            size = (max(1, int(source.height / scale)), max(1, int(source.width / scale)))
            values = source.read(bands, out_shape=(len(bands), *size)).astype(float)
            if ColorInterp.alpha in source.colorinterp:
                shown = source.read(source.colorinterp.index(ColorInterp.alpha) + 1, out_shape=size) > 0
            else:
                shown = source.dataset_mask(out_shape=size) > 0
            extent = list(source.bounds)
            bytes_already = source.dtypes[0] == "uint8"
    if colors is not None:
        table = np.zeros((max(colors) + 1, 4))
        table[list(colors)] = list(colors.values())
        picked = table[np.clip(values[0], 0, len(table) - 1).astype(int)]
        values, shown, bytes_already = np.moveaxis(picked[..., :3], -1, 0), shown & (picked[..., 3] > 0), True
    shown = shown & np.isfinite(values).all(axis=0)
    if not bytes_already and shown.any():
        low, high = np.percentile(values[:, shown], [2, 98])
        values = np.clip((values - low) / max(high - low, 1e-12), 0, 1) * 255
    rgb = np.nan_to_num(values if len(values) == 3 else np.repeat(values, 3, axis=0))
    picture = np.dstack([*rgb, shown * 255]).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(picture, "RGBA").save(buffer, "PNG")
    return _picture(buffer.getvalue(), extent, "EPSG:4326")


# ----------------------------------------------------------------------
# Web map services and weather
# ----------------------------------------------------------------------

#: Services to start from, by the name shown.
SERVICES = {
    "NASA satellite imagery (GIBS)": "https://gibs.earthdata.nasa.gov/wms/epsg3857/best/wms.cgi",
    "NASA imagery, north polar": "https://gibs.earthdata.nasa.gov/wms/epsg3413/best/wms.cgi",
    "NASA imagery, south polar": "https://gibs.earthdata.nasa.gov/wms/epsg3031/best/wms.cgi",
    "NASA Ames forecasts (Bocachica)": "https://bocachica.arc.nasa.gov/wms/",
    "Canadian forecasts (GeoMet)": "https://geo.weather.gc.ca/geomet",
    "US radar (NOAA)": "https://opengeo.ncep.noaa.gov/geoserver/conus/conus_bref_qcd/ows",
    "US radar (Iowa State)": "https://mesonet.agron.iastate.edu/cgi-bin/wms/nexrad/n0q.cgi",
    "GOES East infrared (Iowa State)": "https://mesonet.agron.iastate.edu/cgi-bin/wms/goes_east.cgi",
    "GOES West infrared (Iowa State)": "https://mesonet.agron.iastate.edu/cgi-bin/wms/goes_west.cgi",
    "FAA special use airspace": "https://sua.faa.gov/geoserver/wms",
}


@lru_cache(maxsize=16)
def _capabilities(url: str, fresh: int) -> bytes:
    parts = urlsplit(url)
    if parts.scheme not in ("https", "http"):
        raise HyPlanValueError("The address must start with https:// or http://.")
    query = {k: v for k, v in parse_qsl(parts.query) if k.lower() not in ("request", "service", "version")}
    response = requests.get(
        parts._replace(query=urlencode({
            **query, "SERVICE": "WMS", "REQUEST": "GetCapabilities", "VERSION": "1.3.0"})).geturl(),
        timeout=60, headers=_AGENT)
    response.raise_for_status()
    return response.content


def wms_contents(url: str) -> list[dict[str, Any]]:
    """Layers of a web map service, with their styles and times."""
    now = int(datetime.datetime.now().timestamp() // 1800)
    try:
        root = ElementTree.fromstring(re.sub(rb"<!DOCTYPE[^>\[]*(\[.*?\])?\s*>", b"", _capabilities(url, now), flags=re.DOTALL))
    except requests.RequestException as e:
        raise HyPlanValueError(f"{urlsplit(url).netloc} did not answer: {type(e).__name__}") from None
    except ElementTree.ParseError:
        raise HyPlanValueError("This address is not a web map service.") from None
    for node in root.iter():
        node.tag = node.tag.rpartition("}")[2]
    out: list[dict[str, Any]] = []

    def walk(
        node: Any, crs: list[str], path: str, styles: list[str], above: dict[str, dict[str, str]],
    ) -> None:
        # Layers inside another have its projections, styles and dimensions too.
        crs = [*crs, *(c.text or "" for c in [*node.findall("CRS"), *node.findall("SRS")])]
        name, title = node.findtext("Name"), node.findtext("Title") or ""
        styles = [*styles, *(t for t in (s.findtext("Name") or "" for s in node.findall("Style")) if t not in styles)]
        own: dict[str, dict[str, str]] = {}
        for d in [*node.findall("Dimension"), *node.findall("Extent")]:
            own.setdefault((d.get("name") or "").lower(), {}).update(
                {"values": (d.text or "").strip(), "default": d.get("default") or ""})
        above = {**above, **own}
        if name:
            sizes = dict(above)
            time = sizes.pop("time", {})
            out.append({
                "name": name, "title": title, "group": path,
                "styles": styles,
                "times": time.get("values", ""), "time": time.get("default", ""),
                "dimensions": {k: v for k, v in sizes.items() if k},
                "crs": sorted({c for text in crs for c in text.split() if c in (
                    "EPSG:3857", "EPSG:4326", "CRS:84", "EPSG:3413", "EPSG:3031")})})
        for child in node.findall("Layer"):
            walk(child, crs, title or path, styles, above)

    for top in root.iter("Capability"):
        for layer in top.findall("Layer"):
            walk(layer, [], "", [], {})
    if not out:
        raise HyPlanValueError("This service lists no layers.")
    return out


def _months_on(when: datetime.datetime, months: int) -> datetime.datetime:
    """The same day some months later, or the last day of a shorter month."""
    year, month = divmod(when.year * 12 + when.month - 1 + months, 12)
    return when.replace(year=year, month=month + 1, day=min(when.day, calendar.monthrange(year, month + 1)[1]))


def nearest_time(times: str, when: datetime.datetime) -> str:
    """The latest time a service offers that is not after *when*, as it writes it."""
    options: list[tuple[datetime.datetime, str]] = []

    def parse(text: str) -> datetime.datetime | None:
        if text.lower() in ("current", "now", "present"):
            return datetime.datetime.now(datetime.timezone.utc)
        if re.fullmatch(r"\d{4}(-\d\d)?", text):
            text = f"{text}-01-01"[:10]
        try:
            found = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        return found if found.tzinfo else found.replace(tzinfo=datetime.timezone.utc)

    for item in times.split(","):
        parts = [p.strip() for p in item.strip().split("/")]
        first = parse(parts[0])
        if first is None:
            continue
        if len(parts) < 3:
            options.append((first, parts[0]))
            continue
        last = parse(parts[1]) or first
        step = re.fullmatch(
            r"P(?:(\d+)Y)?(?:(\d+)M)?(?:(\d+)W)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:([\d.]+)S)?)?", parts[2])
        y, mo, w, d, h, mi, s = (float(g or 0) for g in step.groups()) if step else (0.0,) * 7
        months, rest = int(y * 12 + mo), datetime.timedelta(days=w * 7 + d, hours=h, minutes=mi, seconds=s)
        end, at = max(first, min(when, last)), first
        if months:
            count = (end.year - first.year) * 12 + end.month - first.month
            count //= months
            while count > 0 and _months_on(first, count * months) + count * rest > end:
                count -= 1
            at = _months_on(first, count * months) + count * rest
        elif rest:
            at = first + (end - first) // rest * rest
        hours = "T" in parts[0] or at.hour or at.minute or at.second
        written = "%Y-%m-%dT%H:%M:%SZ" if hours else {4: "%Y", 7: "%Y-%m"}.get(len(parts[0]), "%Y-%m-%d")
        options.append((at, at.strftime(written)))
    if not options:
        return ""
    before = [o for o in options if o[0] <= when]
    return max(before)[1] if before else min(options)[1]


def _service_time(settings: dict[str, Any], view: View) -> str:
    """The time to ask a service for: as set, or the one it offers for the slider's; may be empty."""
    return str(settings.get("time") or "").strip() or nearest_time(str(settings.get("times") or ""), view.time)


def _draw_wms(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    url, layer = (str(settings.get(k) or "").strip() for k in ("url", "layer"))
    if not url or not layer:
        raise HyPlanValueError("Give the service's address and choose a layer.")
    if urlsplit(url).scheme not in ("https", "http"):
        raise HyPlanValueError("The address must start with https:// or http://.")
    params = {"LAYERS": layer, "STYLES": str(settings.get("style") or ""), "TRANSPARENT": "TRUE",
              "FORMAT": str(settings.get("format") or "image/png")}
    time = _service_time(settings, view)
    if time:
        params["TIME"] = time
    params.update(parse_qsl(str(settings.get("more") or ""), keep_blank_values=True))
    note = params.get("TIME", "")
    return {"type": "wms", "url": url, "params": params, "note": note,
            "crs": str(settings.get("crs") or "") or None}


def height_of(doc: PlannerDocument, settings: dict[str, Any], view: View) -> float:
    """Altitude to draw: as set, or the flight's at the slider's time."""
    if settings.get("height_ft") not in (None, ""):
        return _number(settings, "height_ft", 0.0)
    flight = doc.flown(view.flight).flight if view.flight else None
    if flight is None:
        return 30_000.0
    seconds = view.when - flight.takeoff_time.timestamp()
    return float(flight._at(min(max(seconds, 0.0), float(flight._knots[-1, 0])))[0, 2])


def _weather_of(settings: dict[str, Any], view: View) -> WeatherData:
    name = str(settings.get("source") or "")
    if name not in view.weather:
        raise HyPlanValueError(
            f"The data {name!r} is not loaded." if name else
            "Get a forecast first, or add your own data with planner.add_weather().")
    return view.weather[name]


def _draw_weather(doc: PlannerDocument, settings: dict[str, Any], view: View) -> dict[str, Any]:
    data = _weather_of(settings, view)
    feet = height_of(doc, settings, view)
    when = view.when
    if settings.get("time"):
        try:
            fixed = datetime.datetime.fromisoformat(str(settings["time"]).replace("Z", "+00:00"))
        except ValueError:
            raise HyPlanValueError(f"{settings['time']!r} is not a time such as 2027-06-15 18:00.") from None
        when = (fixed if fixed.tzinfo else fixed.replace(tzinfo=datetime.timezone.utc)).timestamp()
    if settings.get("field") and settings["field"] not in data.fields:
        settings = {**settings, "field": None}
    made = map_picture(data, settings, when, feet, view.extent, view.crs, view.size)
    at = f"{feet:,.0f} ft, {datetime.datetime.fromtimestamp(when, datetime.timezone.utc):%d %b %H:%M} UTC"
    return _picture(made.png, view.extent, view.crs, legend=made.legend, note=made.note or at)


def draw_slice(
    doc: PlannerDocument, settings: dict[str, Any], view: View, top_ft: float,
) -> dict[str, Any]:
    """The weather under a flight, for the altitude plot."""
    if not view.flight:
        raise HyPlanValueError("Add a flight first.")
    data = _weather_of(settings, view)
    if settings.get("field") and settings["field"] not in data.fields:
        settings = {**settings, "field": None}
    made = slice_picture(data, settings, doc.flown(view.flight), top_ft)
    return {"url": "data:image/png;base64," + base64.b64encode(made.png).decode(),
            "legend": made.legend, "note": made.note, "top_ft": top_ft}


def section_url(doc: PlannerDocument, settings: dict[str, Any], view: View) -> str:
    """Address of a vertical section along the flight from a Mission Support System server."""
    flight = doc.flown(view.flight).flight if view.flight else None
    url, layer = (str(settings.get(k) or "").strip() for k in ("url", "layer"))
    if flight is None or not url or not layer or urlsplit(url).scheme not in ("https", "http"):
        raise HyPlanValueError("Give the service's address and layer, and a flight that can be flown.")
    knots = flight._knots
    picks = np.unique(np.linspace(0, len(knots) - 1, min(len(knots), 40)).astype(int))
    path = ",".join(f"{knots[k, 1]:.3f},{_wrap(float(knots[k, 2])):.3f}" for k in picks)
    low = _number(settings, "top_hpa", 50.0)
    params = {
        "SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.1.1", "LAYERS": layer,
        "STYLES": str(settings.get("style") or ""), "SRS": "VERT:LOGP", "FORMAT": "image/png",
        "BBOX": f"201,1013.25,10,{low:g}", "PATH": path, "WIDTH": "900", "HEIGHT": "320",
        "TRANSPARENT": "FALSE", "TIME": _service_time(settings, view) or f"{view.time:%Y-%m-%dT%H:%M:%SZ}"}
    params.update(parse_qsl(str(settings.get("more") or ""), keep_blank_values=True))
    parts = urlsplit(url)
    return parts._replace(query=urlencode({**dict(parse_qsl(parts.query)), **params})).geturl()


# ----------------------------------------------------------------------
# What there is
# ----------------------------------------------------------------------

def _satellite_names() -> list[str]:
    from ..satellites import SATELLITE_REGISTRY

    return list(SATELLITE_REGISTRY)


_HEIGHTS = (
    _s("low_ft", "Only above", "altitude"), _s("high_ft", "Only below", "altitude"),
    _s("active", "Only when active", "yes_no", False))
_W, _A, _R, _F = "Weather", "Airspace and routes", "Satellites and reference", "Your files"

LAYER_KINDS: dict[str, LayerKind] = {
    "weather": LayerKind("Forecast or your own data", _W, _draw_weather, (
        _s("source", "Data", "weather"), _s("field", "Show", "field"),
        _s("fill", "Draw as", "choice", "filled", choices=FILLS),
        _s("winds", "Winds", "choice", "barbs", choices=WINDS),
        _s("height_ft", "Height", "altitude", help="blank: follow the aircraft"),
        _s("time", "Time (UTC)", "text", help="blank: follow the time slider"),
        _s("palette", "Colors", "choice", "Blue", choices=tuple(PALETTES)),
        _s("low", "Lowest color", "number"), _s("high", "Highest color", "number"),
        _s("steps", "Steps", "number", 8)), ("time", "view", "flight")),
    "wms": LayerKind("Web map service", _W, _draw_wms, (
        _s("url", "Address", "service"), _s("layer", "Layer", "wms_layer"), _s("style", "Style", "text"),
        _s("time", "Time", "text", help="blank: follow the time slider"),
        _s("more", "More parameters", "text", help="such as ELEVATION=200&DIM_INIT_TIME=...")),
        ("time",)),
    "us_airspace": LayerKind("US airspace (FAA)", _A, _draw_us_airspace, (
        _s("show", "Show", "many", ["Special use"], choices=tuple(_US)), *_HEIGHTS), ("time", "view")),
    "openaip": LayerKind("World airspace (OpenAIP)", _A, _draw_openaip, (
        _s("only", "Show", "choice", "all airspace", choices=("all airspace", "flight information regions")),
        _s("country", "Country", "text", help="two letters, such as CA; blank for all"), *_HEIGHTS),
        ("time", "view"), "Canada and most other countries, with flight information regions"),
    "ocean_tracks": LayerKind("Ocean tracks", _A, _draw_ocean_tracks, (
        _s("ocean", "Ocean", "choice", "both", choices=("both", "North Atlantic", "Pacific")),)),
    "airports": LayerKind("Airports", _A, _draw_airports, (), ("view",)),
    "satellites": LayerKind("Satellite tracks", _R, _draw_satellites, (
        _s("satellites", "Satellites", "many", [], choices=_satellite_names()),
        _s("hours", "Hours before and after the flight", "number", 1),
        _s("swath", "Show what they see", "yes_no", True)), ("time", "flight")),
    "swaths": LayerKind("Ground seen by the sensor", _R, _draw_swaths, (
        _s("flights", "For", "choice", "all flights", choices=("all flights", "this flight")),), ("flight",)),
    "reach": LayerKind("Reach of the aircraft", _R, _draw_reach, (
        _s("center", "From", "text", help="blank: the flight's start"),
        _s("hours", "Hours", "text", help="such as 2, 4, 6; blank: full endurance"),
        _s("trip", "Trip", "choice", "there and back", choices=("there and back", "one way")),
        _s("station_min", "Minutes there", "number", 0), _s("reserve_min", "Reserve (min)", "number", 0)),
        ("time", "flight")),
    "rings": LayerKind("Range rings", _R, _draw_rings, (
        _s("center", "Around", "text", help="blank: the flight's start"),
        _s("spacing_nmi", "Apart", "distance", 100), _s("count", "Rings", "number", 5),
        _s("bearings", "Bearing lines every (deg)", "number", 30)), ("flight", "places")),
    "coast": LayerKind("Distance from the coast", _R, _draw_coast_distance, (
        _s("nmi", "Distances (nmi)", "text", "12"),), ("view",)),
    "night": LayerKind("Day and night", _R, _draw_night, (
        _s("angles", "Lines of sun elevation (deg)", "many", [], choices=(15, 30, 45, 60, 75)),), ("time",)),
    "geostationary": LayerKind("Geostationary view", _R, _draw_geostationary, (
        _s("satellites", "Satellites", "many", ["GOES-West"], choices=tuple(_GEO)),
        _s("longitude", "or longitude", "number"),
        _s("angles", "Viewing angles (deg)", "text", "60, 70"))),
    "aeronet": LayerKind("AERONET aerosol", _R, _draw_aeronet, (), ("time", "view")),
    "shapes": LayerKind("KML, GeoJSON or shapefile", _F, _draw_shapes_file, (
        _s("file", "File", "file", accept=".kml,.kmz,.json,.geojson,.zip"),)),
    "labels": LayerKind("Labels or landmarks", _F, _draw_labels, (
        _s("file", "File", "file", accept=".txt,.csv,.dat"),)),
    "picture": LayerKind("Picture or GeoTIFF", _F, _draw_picture, (
        _s("file", "File", "file", accept=".png,.jpg,.jpeg,.gif,.webp,.tif,.tiff"),
        _s("link", "or link", "text"),
        _s("region", "Region", "choice", "as below", choices=("as below", *REGIONS)),
        _s("north", "North edge", "number"), _s("south", "South edge", "number"),
        _s("west", "West edge", "number"), _s("east", "East edge", "number"),
        _s("drawn_in", "Drawn in", "choice", "latitude and longitude",
           choices=("latitude and longitude", "Web Mercator"))), (),
        "A GeoTIFF needs no edges. Regions are those of Tropical Tidbits maps."),
}


def sensor_names() -> list[str]:
    """Sensors with a swath, once each."""
    out: dict[int, str] = {}
    for name, kind in SENSOR_REGISTRY.items():
        if callable(getattr(kind, "swath_width", None)):
            known = out.get(id(kind))
            out[id(kind)] = name if known is None or ("-" in name and "-" not in known) else known
    return sorted(out.values(), key=str.lower)


def draw(doc: PlannerDocument, layer: dict[str, Any], view: View) -> dict[str, Any]:
    """What to show for a layer.

    Raises:
        HyPlanValueError: With what to do about it, if it cannot be drawn.
    """
    kind = LAYER_KINDS.get(layer["kind"])
    if kind is None:
        raise HyPlanValueError(f"This HyPlan has no layer {layer['kind']!r}.")
    settings = {s["key"]: s["default"] for s in kind.settings if s["default"] is not None}
    settings.update({k: v for k, v in layer.get("settings", {}).items() if v is not None})
    try:
        return kind.draw(doc, settings, view)
    except HyPlanError:
        raise
    except requests.RequestException as e:
        host = urlsplit(getattr(e.request, "url", "") or "").netloc or "The service"
        raise HyPlanValueError(f"{host} did not answer. Try again later.") from e


