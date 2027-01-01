"""Read and write flight files from Leslie Lait's Goddard Flight Planner.

A ``.flt`` file is a list of maneuvers, not a track.  :func:`read_lait` loads
the list, and :meth:`LaitFlight.to_script` turns it into HyPlan steps (see
:mod:`hyplan.script`), which any HyPlan aircraft can fly.  :func:`to_lait`
writes a script, or a computed flight plan, as maneuvers.

His files use kilometers, minutes, and meters per second.
"""

from __future__ import annotations

import datetime
import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pint import Quantity
from pyproj import Geod

from .aircraft import NASA_ER2, Aircraft
from .airports import Airport
from .exceptions import HyPlanValueError
from .maneuvers import FlightBuilder
from .moving_lines import _degrees
from .script import (
    _BLOCKS,
    _STATE,
    STEP_KINDS,
    FlightScript,
    Place,
    _airport_near,
    resolve_places,
)
from .units import ureg
from .waypoint import Waypoint

if TYPE_CHECKING:
    import geopandas as gpd

__all__ = ["LaitFlight", "read_lait", "to_lait"]

logger = logging.getLogger(__name__)

_GEOD = Geod(ellps="WGS84")

_FT, _NMI, _KT, _FPM = 1000.0 / 0.3048, 1.0 / 1.852, 3600.0 / 1852.0, 60.0 / 0.3048
"""HyPlan's units in his: feet per km, nmi per km, knots and ft/min per m/s."""
_DEFINITIONS = {
    "define_var": "VALUE", "define_hdist": "HDIST", "define_vdist": "VDIST",
    "define_hspeed": "HSPEED", "define_vspeed": "VSPEED",
}
_TOP_KM = 25.0
"""Higher than any aircraft gets: his way to say as high as possible."""


@dataclass
class LaitFlight:
    """A flight read from a ``.flt`` (or ``.mflt`` macro) file."""

    name: str
    steps: list[tuple[str, dict[str, Any]]]
    """Maneuver names and parameters, in the file's units."""
    locations: dict[str, tuple[float, float]] = field(default_factory=dict)
    """Named locations as ``(latitude, longitude)``."""
    start: tuple[float, float] | None = None
    """Starting ``(latitude, longitude)``; None for a macro."""
    takeoff_time: datetime.datetime | None = None
    """UTC takeoff time."""
    aircraft_type: str = ""
    notes: str = ""
    version: str = ""
    location_info: dict[str, dict[str, str]] = field(default_factory=dict)
    """Each location's ``type``, ``note`` and ``spec``, where given."""
    start_state: dict[str, float] = field(default_factory=dict)
    """Altitude (km), heading and so on at the start."""

    def build(
        self,
        aircraft: Aircraft,
        *,
        airport: Airport | None = None,
        builder: FlightBuilder | None = None,
        cruise_climb_rate: Quantity | None = None,
        wind_speed: Quantity | None = None,
        wind_direction: float | None = None,
        wind_source: Any = None,
    ) -> FlightBuilder:
        """Fly the maneuvers with *aircraft*; call ``plan()`` on the result.

        HyPlan's aircraft model sets speeds, climb rates and turn radii, so
        times and the ends of climbs will differ from Lait's planner.
        Steps flown differently, such as a turn that is too tight for the
        aircraft, are logged as warnings.

        Args:
            aircraft: Aircraft to fly it.
            airport: Departure airport.  By default the nearest one to the
                file's starting point.
            builder: Add the steps to this flight instead of starting a new
                one.  Use this for macros.  It is what ``build()`` of another
                flight returns.
            cruise_climb_rate: Defaults to ``aircraft.cruise_climb_rate``.
                If neither is set, cruise-climb legs are flown level.
            wind_speed: As for :class:`~hyplan.maneuvers.FlightBuilder`.
            wind_direction: As for ``FlightBuilder``.
            wind_source: As for ``FlightBuilder``.

        Raises:
            HyPlanValueError: If a step is not supported, or the aircraft
                cannot fly it.  The message gives the step's number.
        """
        if builder is not None and not isinstance(builder, FlightBuilder):
            raise HyPlanValueError(
                "builder must be a FlightBuilder, such as the one that flight.build(aircraft) "
                f"returns, not a {type(builder).__name__}.")
        if builder is None and self.start is None:
            raise HyPlanValueError("A macro has no starting point; pass builder=.")
        script = self._script()
        if builder is None:
            script.start = airport if airport is not None else self._start()
        script.steps = _within_ceiling(script.steps, aircraft)
        if cruise_climb_rate is not None:
            for step in script.steps:
                if step.get("cruise_climb"):
                    step["rate_fpm"] = cruise_climb_rate.m_as("foot/minute")
        return script.build(
            aircraft, builder=builder, wind_speed=wind_speed,
            wind_direction=wind_direction, wind_source=wind_source)

    def to_script(self) -> FlightScript:
        """The flight as HyPlan steps, with its loops, variables and linked places.

        Raises:
            HyPlanValueError: If a maneuver is unknown, or a flight takes off
                where HyPlan knows no airport.
        """
        script = self._script()
        script.start = self._start()
        return script

    def _start(self) -> Airport | Waypoint | None:
        if self.start is None:
            return None
        if not self.steps or any(name.startswith("takeoff") for name, _ in self.steps):
            return _airport_near(*self.start)
        return Waypoint(
            *self.start, self.start_state.get("HEADING", 0.0),
            self.start_state.get("ALT", 0.0) * ureg.km, name="Start")

    def _script(self) -> FlightScript:
        """The script without its starting point."""
        unknown = sorted({name for name, _ in self.steps if name not in _READERS})
        if unknown:
            raise HyPlanValueError(
                f"{self.name}: HyPlan cannot fly these maneuvers: " + ", ".join(unknown))
        script = FlightScript(
            self.name, takeoff_time=self.takeoff_time, notes=self.notes, version=self.version)
        for name, (lat, lon) in self.locations.items():
            info = self.location_info.get(name, {})
            formula = _formula(info.get("spec", ""), name)
            script.places[name] = Place(
                lat, lon, formula, info.get("note", ""), info.get("type", ""))
        usual: dict[str, Any] = {}
        depth, jumps = 0, any(name == "goto" for name, _ in self.steps)
        for name, params in self.steps:
            depth += (name in _OPENERS) - (name in _CLOSERS)
            if name in ("set_parm_defs", "unset_parm_defs"):
                if depth or jumps:
                    logger.warning(
                        "%s: %s is applied to the maneuvers listed after it, not in the order "
                        "flown; check the repeats, conditions and jumps", self.name, name)
                if name == "set_parm_defs":
                    usual.update(params)
                else:
                    for key in params:
                        usual.pop(key, None)
                continue
            reader = _Params({**usual, **params})
            script.steps += _READERS[name](reader)
            if unused := reader.unused(params):
                logger.warning("%s: HyPlan ignores %s in %s", self.name, ", ".join(unused), name)
        return script


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------

def read_lait(filepath: str | Path) -> LaitFlight:
    """Read a ``.flt`` flight or ``.mflt`` macro.

    Raises:
        HyPlanValueError: If the file is not in Lait's format.
    """
    path = Path(filepath)
    lines = [
        line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
    ]
    flight = LaitFlight(path.stem, [])
    section: list[str] = []
    values: dict[str, Any] = {}
    found = False
    for number, line in enumerate(lines, start=1):
        if not line:
            continue
        depth = section[-1] if section else ""
        if line.startswith("begin "):
            kind = line.split()[1]
            section.append(kind)
            values = {}
            found = found or kind == "ops"
        elif line.startswith("end "):
            kind = line.split()[1]
            if depth != kind:
                raise HyPlanValueError(
                    f"{path.name} line {number}: found {line!r} inside {depth or 'nothing'!r}.")
            section.pop()
            parent = section[-1] if section else ""
            if parent == "locs":
                try:
                    flight.locations[kind.upper()] = (float(values["LAT"]), float(values["LON"]))
                    info = {key: _text(values[key.upper()]) for key in ("type", "note", "spec")
                            if _text(values.get(key.upper(), ""))}
                    if info:
                        flight.location_info[kind.upper()] = info
                except (KeyError, TypeError, ValueError):
                    raise HyPlanValueError(
                        f"{path.name}: location {kind} has no usable position.") from None
            elif parent == "ops":
                flight.steps.append((kind.lower(), values))
            elif kind == "init_state" and "LAT" in values and "LON" in values:
                flight.start = (float(values["LAT"]), _wrap(float(values["LON"])))
                flight.start_state = {
                    k: v for k, v in values.items() if isinstance(v, float)}
            values = {}
        elif "=" in line:
            key, text = (part.strip() for part in line.split("=", 1))
            value = _parse_value(text)
            values[key.upper()] = value
            if depth == "flight" and key == "fltname":
                flight.name = _text(value)
            elif depth == "flight" and key == "fltversion":
                flight.version = _text(value)
            elif depth.startswith("flt_ac_") and key == "type":
                flight.aircraft_type = str(value)
            elif depth == "flt_plan" and key == "takeoff":
                flight.takeoff_time = _parse_time(str(value), path.name)
            elif depth == "flt_plan" and key == "notes":
                flight.notes = (
                    "\n".join(map(str, value)) if isinstance(value, list) else str(value))
    if section:
        raise HyPlanValueError(f"{path.name} ends inside {section[-1]!r}.")
    if not found:
        raise HyPlanValueError(f"{path.name} is not a Lait flight file: it has no maneuvers.")
    flight.locations = {k: (lat, _wrap(lon)) for k, (lat, lon) in flight.locations.items()}
    return flight


def _text(value: Any) -> str:
    """Text from a parsed value; whole numbers lose their decimal point."""
    return f"{value:g}" if isinstance(value, float) else str(value)


def _wrap(lon: float) -> float:
    return (lon + 180.0) % 360.0 - 180.0


def _parse_time(text: str, where: str) -> datetime.datetime | None:
    if not text:
        return None
    try:
        time = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise HyPlanValueError(f"{where}: cannot read takeoff time {text!r}.") from None
    return time if time.tzinfo else time.replace(tzinfo=datetime.timezone.utc)


def _parse_value(text: str) -> Any:
    """A number, a string, or a list of either."""
    if text.startswith("["):
        items = re.findall(r"'[^']*'|\"[^\"]*\"|[^,\[\]\s]+", text)
        return [_parse_value(item) for item in items]
    if len(text) >= 2 and text[0] in "'\"" and text[-1] == text[0]:
        return text[1:-1].replace("&quot;", '"')
    try:
        return float(text)
    except ValueError:
        return text


# ----------------------------------------------------------------------
# His maneuvers as HyPlan steps
# ----------------------------------------------------------------------

def _rewrite(text: str, function: str, count: int, change: Callable[..., str]) -> str:
    """Replace each call of *function*, given its arguments as text."""
    out = ""
    while match := re.search(rf"(?<![\w$]){function}\s*\(", text, re.IGNORECASE):
        args, depth, start = [], 0, match.end()
        for end in range(match.end(), len(text)):
            if depth == 0 and text[end] in ",)":
                args.append(_rewrite(text[start:end].strip(), function, count, change))
                start = end + 1
                if text[end] == ")":
                    break
            depth += (text[end] == "(") - (text[end] == ")")
        else:
            raise HyPlanValueError(f"{text!r} has a bracket that is not closed")
        if len(args) != count:
            raise HyPlanValueError(f"{text!r} must give {function.lower()} {count} values")
        out += text[:match.start()] + change(*args)
        text = text[end + 1:]
    return out + text


def _bracketed(text: str) -> bool:
    """Whether the brackets in a piece of an expression belong together."""
    depth = 0
    for c in text:
        depth += (c == "(") - (c == ")")
        if depth < 0:
            return False
    return depth == 0


def _expression(text: str) -> str:
    """One of his expressions in HyPlan's terms, still in his units."""
    text = text.strip().lstrip("=").strip()
    for his, ours in (("FROM", "offset_km"), ("DISTANCE", "distance_km"), ("BEARING", "bearing"),
                      ("TRUNCATE", "trunc"), ("ROUND", "round")):
        text = re.sub(rf"\b{his}\s*\(", f"{ours}(", text, flags=re.IGNORECASE)
    # His points give the longitude first.
    return _rewrite(text, "POINT", 2, lambda lon, lat: f"point({lat}, {lon})").strip()


def _formula(spec: str, name: str) -> str:
    """A location's definition.  His files mark a base location with its own name."""
    formula = _expression(spec)
    return "" if formula.upper() == name else formula


_OPTIONAL = {
    "SPEED", "TAS_BOOST", "PATH_TYPE", "BOOST", "RISE_RATE", "DESC_RATE", "TURN_RADIUS",
    "RIGHT", "LEFT", "LENGTHYTURN"}
"""Settings that any of his maneuvers may have."""
_OPENERS, _CLOSERS = {"for", "while", "repeat", "if"}, {"next", "endwhile", "until", "endif"}


class _Params:
    """The parameters of one of his maneuvers, converted as they are read."""

    def __init__(self, params: dict[str, Any]):
        self.params = params
        self.used: set[str] = set()

    def unused(self, given: dict[str, Any]) -> list[str]:
        """Settings of its own that the maneuver's reader did not ask for."""
        return [
            key for key, value in given.items()
            if key in _OPTIONAL and key not in self.used and value not in (None, "", 0.0)
            and (key != "PATH_TYPE" or str(value).lower() == "rhumb")]

    def value(self, key: str, factor: float = 1.0) -> Any:
        """A number or expression in HyPlan's units, or None."""
        self.used.add(key)
        value = self.params.get(key)
        if value is None or value == "":
            return None
        if isinstance(value, str):
            text = _expression(value)
            return f"={text}" if factor == 1.0 else f"=({text}) * {factor:.9g}"
        return float(value) * factor

    def text(self, key: str) -> str:
        self.used.add(key)
        return _text(self.params.get(key, "")).strip()

    def location(self, key: str = "LOC") -> str:
        text = self.text(key)
        return f"={_expression(text)}" if text.startswith(("=", "$")) else text

    def point(self, lat: str = "LAT", lon: str = "LON") -> list[Any]:
        return [self.value(lat), self.value(lon)]

    def side(self) -> str | None:
        # As in his planner, right wins if both are set, even one as a default.
        self.used |= {"RIGHT", "LEFT"}
        for side in ("RIGHT", "LEFT"):
            if self.params.get(side) not in (None, "", 0.0):
                return side.lower()
        return None

    def altitude(self, key: str = "ALT") -> Any:
        return self.value(key, _FT)

    def speed(self) -> dict[str, Any]:
        return {"speed_kt": self.value("SPEED", _KT), "speed_factor": self.value("TAS_BOOST")}

    def leg(self) -> dict[str, Any]:
        rhumb = self.text("PATH_TYPE").lower() == "rhumb"
        return {**self.speed(), "path": "constant bearing" if rhumb else None}

    def cruise(self) -> dict[str, Any]:
        return {"cruise_climb": True, "rate_factor": self.value("BOOST")}

    def turn(self) -> dict[str, Any]:
        return {"radius_nmi": self.value("TURN_RADIUS", _NMI), "direction": self.side()}


def _step(do: str, **settings: Any) -> dict[str, Any]:
    known = {s.key for s in STEP_KINDS[do].settings}
    return {"do": do, **{k: v for k, v in settings.items() if v is not None and k in known}}


def _turn_angle(p: _Params) -> list[dict[str, Any]]:
    """His planner adds the angle to the heading, then turns there.

    So whole turns do not count, and without a side it turns the shorter way.
    """
    angle, side = p.value("ANGLE"), p.side()
    if isinstance(angle, str):
        angle = _TURNS[side][0].format(angle.lstrip("="))
    elif angle is not None:
        angle = (angle + 180.0) % 360.0 - 180.0 if side is None else (
            angle % 360.0 - (360.0 if side == "left" else 0.0))
        if angle == 0.0:
            return []
    return [_step("turn", angle=angle, radius_nmi=p.turn()["radius_nmi"])]


# Turn angles worked out from an expression: to write it, and to recognize it.
_TURNS = {
    None: ("=(({}) + 180) % 360 - 180", r"=\(\((.*)\) \+ 180\) % 360 - 180"),
    "left": ("=({}) % 360 - 360", r"=\((.*)\) % 360 - 360"),
    "right": ("=({}) % 360", r"=\((.*)\) % 360"),
}


def _circle_deg(p: _Params) -> list[dict[str, Any]]:
    degrees, turn = p.value("DEG"), p.turn()
    right = turn["direction"] == "right"
    if isinstance(degrees, float) and degrees < 0:
        degrees, right = -degrees, not right
    # His circles go left unless told otherwise.
    return [_step("circle", degrees=degrees, **{**turn, "direction": "right" if right else "left"})]


def _circle_time(p: _Params, **more: Any) -> list[dict[str, Any]]:
    turn = p.turn()
    return [_step("circle", minutes=p.value("TIME"), **{
        **turn, "direction": turn["direction"] or "left"}, **more)]


def _spiral(p: _Params) -> list[dict[str, Any]]:
    return [_step("spiral", altitude_ft=p.altitude(), **{
        **p.turn(), "direction": p.side() or "left"})]


def _crenellate(p: _Params, **more: Any) -> list[dict[str, Any]]:
    levels = [p.altitude("ALT1"), p.altitude("ALT2")]
    if all(isinstance(level, float) for level in levels):
        levels.sort()
    return [_step(
        "crenellate", low_ft=levels[0], high_ft=levels[1], times=p.value("N"), **more)]


def _straight_to(p: _Params) -> list[dict[str, Any]]:
    """A straight leg to a point and an altitude."""
    route = [*p.point(), p.altitude()]
    if p.text("TURN_TYPE").lower() == "instant":
        if not any(isinstance(value, str) for value in route):
            return [_step("follow", route=[route], **p.speed())]
        logger.warning(
            "An instant turn toward a point given by a variable is flown as an ordinary turn")
    return [_step(
        "fly_to", to=route[:2], altitude_ft=route[2], level_change="gradual", **p.leg())]


def _procedure(points: str, land: bool) -> Callable[[_Params], list[dict[str, Any]]]:
    """A NASA Edwards ER-2 departure or arrival."""
    route = [
        [float(lat), _wrap(float(lon)), round(float(km) * _FT, 1)]
        for lat, lon, km in (point.split() for point in points.split(","))]

    def read(p: _Params) -> list[dict[str, Any]]:
        follow = _step("follow", route=[list(point) for point in route])
        if land:
            return [follow, {"do": "land"}]
        return [_step("takeoff", altitude_ft=2.9 * _FT, heading=61.0), follow]

    return read


_CLIMB_OUT = (
    "35.0058 -117.73 4.3, 35.2041 -117.71 7.2, 35.2538 -117.657 7.95, 35.2082 -117.347 9.65,"
    "35.1446 -117.306 10.1, 34.9811 -117.42 11.1, 34.8434 -117.896 12.1, 34.8433 -117.969 12.3,"
    "35.2785 -118.318 12.3, 35.5195 -118.129 12.83, 35.5954 -118.143 12.95, 35.6003 -118.225 13.1,")
_TO_PACIFIC = (
    "35.1936 -118.609 13.99, 34.7126 -118.541 14.7, 34.6318 -118.581 14.8, 34.6913 -120.225 15.2,"
    "34.6222 -120.295 15.3, 34.52 -120.3 15.45, 34.3194 -120.277 15.57, 33.4833 -122.5833 16.115")
_TO_ATLANTIC = (
    "35.6973 -118.1992 14.3, 35.8627 -117.4085 15.4, 35.8434 -115.8693 16.244,"
    "33.5731 -114.6439 16.3, 32.9077 -114.6373 16.3, 32.5595 -114.0002 16.35,"
    "31.6164 -110.9964 16.5, 32.0660 -108.3220 16.6, 32.0548 -106.2127 16.7,"
    "30.5368 -102.1349 16.8, 30.1755 -101.0394 16.85, 29.3482 -100.2732 16.9,"
    "26.7864 -97.8805 17.0, 26.9516 -97.2156 17.05, 26.9411 -96.5466 17.1")
_LET_DOWN = (
    "35.3021 -118.388 13.1131, 34.85 -118.083 12.954, 34.9932 -117.415 12.192,"
    "35.1976 -117.298 11.9271, 35.2491 -117.702 9.42015, 35.0615 -117.73 7.9376,"
    "35.0626 -117.497 6.45963, 35.2307 -117.528 5.08345, 35.2296 -117.706 3.87736,"
    "34.9867 -117.74 1.77576, 34.9194 -117.872 0.8")
_FROM_PACIFIC = (
    "34.2334 -120.5 18.5, 34.4 -120.3 18.5, 34.7 -120.3 18.5, 34.6167 -118.533 18.3,"
    "35.25 -118.592 14.9069,")
_FROM_ATLANTIC = (
    "26.9411 -96.5466 18.5, 26.9516 -97.2156 18.5, 26.7864 -97.8805 18.5, 29.3482 -100.2732 18.5,"
    "30.1755 -101.0394 18.5, 30.5368 -102.1349 18.5, 32.0548 -106.2127 18.5,"
    "32.0660 -108.3220 18.5, 31.6164 -110.9964 18.5, 32.5595 -114.0002 18.5,"
    "32.9077 -114.6473 18.5, 33.5731 -114.6439 18.5, 35.8434 -115.8693 18.5,"
    "35.8659 -117.4056 18.5, 35.7416 -117.9720 18.3, 35.25 -118.592 14.9069,")

_READERS: dict[str, Callable[[_Params], list[dict[str, Any]]]] = {
    # takeoff and landing
    "takeoff_alt_heading": lambda p: [_step(
        "takeoff", altitude_ft=p.altitude(), heading=p.value("HEADING") or 0.0)],
    "takeoff_alt_towardsloc": lambda p: [_step(
        "takeoff", altitude_ft=p.altitude(), toward=p.location())],
    "takeoff_alt_spiral": lambda p: [_step("takeoff", altitude_ft=p.altitude(), spiral=True)],
    "takeoff_alt_cont": lambda p: [_step("climb", altitude_ft=p.altitude())],
    "takeoff_turn_topnt": lambda p: [_step(
        "turn_toward", to=p.point(), vertical="climb", **p.turn())],
    "takeoff_edw_dinty": _procedure(_CLIMB_OUT + _TO_PACIFIC, land=False),
    "takeoff_edw_atlantic": _procedure(_CLIMB_OUT + _TO_ATLANTIC, land=False),
    "landing_dinty_edw": _procedure(_FROM_PACIFIC + _LET_DOWN, land=True),
    "landing_atlantic_edw": _procedure(_FROM_ATLANTIC + _LET_DOWN, land=True),
    "landing_alt_spiral": lambda p: [_step("land", at="=here")],
    "landing_alt": lambda p: [_step("land", at="=here")],
    "landing_toloc": lambda p: [_step("land", at=p.location())],
    "landing_topnt": lambda p: [_step("land", at=p.point())],
    # straight legs
    "stlevel_time": lambda p: [_step("fly", minutes=p.value("TIME"), **p.speed())],
    "stlevel_dist": lambda p: [_step("fly", distance_nmi=p.value("DIST", _NMI), **p.speed())],
    "stlevel_toloc": lambda p: [_step("fly_to", to=p.location(), **p.leg())],
    "stlevel_topnt": lambda p: [_step("fly_to", to=p.point(), **p.leg())],
    "stlevel_time_toloc": lambda p: [_step(
        "fly", minutes=p.value("TIME"), toward=p.location(), **p.speed())],
    "cruise_toloc": lambda p: [_step("fly_to", to=p.location(), **p.leg(), **p.cruise())],
    "cruise_topnt": lambda p: [_step("fly_to", to=p.point(), **p.leg(), **p.cruise())],
    "cruise_dist": lambda p: [_step(
        "fly", distance_nmi=p.value("DIST", _NMI), **p.speed(), **p.cruise())],
    "cruise_time": lambda p: [_step(
        "fly", minutes=p.value("TIME"), **p.speed(), **p.cruise())],
    "cruise_desc_toloc": lambda p: [_step(
        "fly_to", to=p.location(), altitude_ft=p.altitude(), **p.leg(), **p.cruise())],
    "cruise_asc_toloc": lambda p: [_step(
        "fly_to", to=p.location(), altitude_ft=p.altitude(), **p.leg(), **p.cruise())],
    "stnonlevel_toloc_alt": lambda p: [_step(
        "fly_to", to=p.location(), altitude_ft=p.altitude(), level_change="gradual", **p.leg())],
    "stnonlevel_topnt_alt": _straight_to,
    "stnonlevel_time_alt": lambda p: [_step(
        "fly", minutes=p.value("TIME"), altitude_ft=p.altitude(), **p.speed())],
    # climbs and descents
    "ascend_alt": lambda p: [_step("climb", altitude_ft=p.altitude())],
    "descend_alt": lambda p: [_step("descend", altitude_ft=p.altitude())],
    "ascend_by_delta": lambda p: [_step("climb", by_ft=p.altitude("DELTA"))],
    "descend_by_delta": lambda p: [_step("descend", by_ft=p.altitude("DELTA"))],
    "ascend_toloc_alt": lambda p: [_step(
        "fly_to", to=p.location(), altitude_ft=p.altitude(), **p.leg())],
    "descend_toloc_alt": lambda p: [_step(
        "fly_to", to=p.location(), altitude_ft=p.altitude(), **p.leg())],
    "ascend_toloc": lambda p: [_step(
        "fly_to", to=p.location(), altitude_ft=_TOP_KM * _FT, level_change="partial",
        **p.speed())],
    "asc_toloc": lambda p: [_step(
        "fly_to", to=p.location(), altitude_ft=p.altitude("CEILING") or _TOP_KM * _FT,
        level_change="partial", **p.speed())],
    "descend_toloc": lambda p: [_step(
        "fly_to", to=p.location(), altitude_ft=0.0, level_change="partial", **p.speed())],
    "desc_toloc": lambda p: [_step(
        "fly_to", to=p.location(), altitude_ft=p.altitude("FLOOR") or 0.0,
        level_change="partial", **p.speed())],
    "spiral_alt": _spiral,
    "stationkeeping_alt": _spiral,
    "cren_time": lambda p: _crenellate(p, minutes=p.value("TIME")),
    "cren_toloc": lambda p: _crenellate(p, to=p.location(), high_share=p.value("FRACTION")),
    "cruise_dive_toloc": lambda p: [_step(
        "dive", to=p.location(), altitude_ft=p.altitude(), minutes=p.value("TIME"),
        position=p.value("POSITION"), **p.cruise())],
    # turns
    "turn_heading": lambda p: [_step("turn_to", heading=p.value("HEADING"), **p.turn())],
    "turn_angle": _turn_angle,
    "turn_toloc": lambda p: [_step("turn_toward", to=p.location(), **p.turn())],
    "turn_topnt": lambda p: [_step("turn_toward", to=p.point(), **p.turn())],
    **{f"{way}_turn_toloc": (lambda p, v=vertical: [_step(
        "turn_toward", to=p.location(), vertical=v, **p.turn())])
       for way, vertical in (("ascend", "climb"), ("descend", "descend"))},
    **{f"{way}_turn_topnt": (lambda p, v=vertical: [_step(
        "turn_toward", to=p.point(), vertical=v, **p.turn())])
       for way, vertical in (("ascend", "climb"), ("descend", "descend"))},
    "circle_deg": _circle_deg,
    "circle_time": _circle_time,
    "circle_climb": lambda p: _circle_time(p, cruise_climb=True, rate_factor=p.value("BOOST")),
    # time on station
    "racetrack_loc": lambda p: [_step(
        "racetrack", to=p.location(), laps=p.value("N") or 1.0,
        width_nmi=p.value("WIDTH", _NMI), direction=p.side() or "left", **p.speed())],
    "stationkeeping": lambda p: [_step("hold", minutes=p.value("TIME"))],
    "cruise_circ": lambda p: [_step(
        "orbit", around=p.point("CLAT", "CLON"), radius_nmi=p.value("RADIUS", _NMI),
        minutes=p.value("TIME"), exit=p.location("EXITLOC") or None, **p.cruise())],
    "cruise_rect": lambda p: [_step(
        "box", southwest=p.point("SOUTHLAT", "WESTLON"), northeast=p.point("NORTHLAT", "EASTLON"),
        minutes=p.value("TIME"), exit=p.location("EXITLOC") or None, **p.cruise())],
    # variables, repeats and notes
    **{name: (lambda p, k=key: [_step(
        "set", variable=p.text("VARIABLE").lstrip("$"), value=p.value(k))])
       for name, key in _DEFINITIONS.items()},
    "define_pos": lambda p: [_step(
        "set", variable=p.text("VARIABLE").lstrip("$"), value=_moved(p, "LOC"))],
    "define_loc": lambda p: [_step(
        "set_place", place=p.text("LNAME").upper(), at=_moved(p, "LOCBASE"))],
    "for": lambda p: [_step(
        "for", variable=p.text("VARIABLE").lstrip("$"), start=p.value("START") or 0.0,
        stop=p.value("STOP") or 0.0, by=p.value("INC"))],
    "next": lambda p: [_step("end_for")],
    "while": lambda p: [_step("while", test=p.value("TEST") or 0.0)],
    "endwhile": lambda p: [_step("end_while")],
    "repeat": lambda p: [_step("repeat")],
    "until": lambda p: [_step("end_repeat", until=1.0 if p.value("TEST") is None else p.value("TEST"))],
    "if": lambda p: [_step("if", test=p.value("TEST") or 0.0)],
    "else": lambda p: [_step("else")],
    "endif": lambda p: [_step("end_if")],
    "label": lambda p: [_step("label", label=p.text("LABEL"))],
    "goto": lambda p: [_step("go_to", label=p.text("LABEL"))],
    "comment": lambda p: [_step("note", text=p.text("NOTE"))],
    "print_msg": lambda p: [_step("show", text=p.text("MESSAGE") or "message")],
    "print_var": lambda p: [_step("show", value=p.text("VARIABLE").lstrip("$"))],
    "print_state": lambda p: [_step("show")],
    "throw_error": lambda p: [_step("stop", text=p.text("MESSAGE") or "error")],
    "null": lambda p: [],
    "set_parm_defs": lambda p: [],
    "unset_parm_defs": lambda p: [],
}


def _moved(p: _Params, key: str) -> str:
    """A location moved by HEADING and DIST, where given."""
    base = p.location(key).lstrip("=")
    distance = p.value("DIST")
    if distance is None:
        return f"={base}"
    bearing = p.value("HEADING")
    return f"=offset_km({base}, {str(distance).lstrip('=')}, {str(bearing or 0.0).lstrip('=')})"


def _within_ceiling(steps: list[dict[str, Any]], aircraft: Aircraft) -> list[dict[str, Any]]:
    """Copies of the steps that climb as far as they can only to where *aircraft* can go."""
    ceiling = aircraft.service_ceiling.m_as(ureg.foot)
    return [
        {**step, "altitude_ft": ceiling}
        if step.get("level_change") == "partial" and isinstance(step.get("altitude_ft"), (int, float))
        and step["altitude_ft"] > ceiling else dict(step)
        for step in steps]


# ----------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------

# Aircraft in Lait's planner: text to look for, his object, his label.
_LAIT_AIRCRAFT = (
    ("ER-2", "er2", "ER-2", "ER2"),
    ("DC-8", "dc8", "DC-8", "DC8"),
    ("WB-57", "wb57", "WB-57", "WB57"),
    ("Gulfstream V", "gv", "G-V", "GV"),
    ("Twin Otter", "twinotter", "Twin-Otter", "TWINOTTER"),
    ("Sherpa", "sherpa", "C-23B Sherpa", "SHERPA"),
    ("Learjet", "lj25", "Lear", "LJ25"),
    ("Cessna", "cessna", "Cessna 206H Stationair", "CESSNA"),
    ("Global Hawk", "globalhawk", "Global Hawk", "GLOBALHAWK"),
)


def to_lait(
    plan: gpd.GeoDataFrame | FlightScript,
    filepath: str | Path,
    aircraft: Aircraft | str,
    takeoff_time: datetime.datetime | None = None,
    mission_name: str = "",
) -> None:
    """Write a flight as a ``.flt`` file for Lait's planner.

    A :class:`~hyplan.script.FlightScript` keeps its repeats, variables and
    linked places.  If it has steps that his planner lacks, such as flight
    lines, write its plan instead.  A name ending in ``.mflt`` writes a macro.
    Place names become capitals, digits and underscores, as his planner needs.

    A plan becomes maneuvers: level legs to named points, climbs, cruise
    climbs, spirals, turns and holds.  His planner works out its own speeds
    and climb rates, so its times will differ.

    Flight lines become ordinary legs, and turns between them are left to
    his planner.  Wind is not written.

    Args:
        plan: Flight plan from :func:`~hyplan.planning.compute_flight_plan`,
            starting at takeoff or in the air, or a flight script.
        filepath: Output path.
        aircraft: The aircraft, or the name of one that Lait's planner has:
            ER-2, DC-8, WB-57, Gulfstream V, Twin Otter, Sherpa, Learjet,
            Cessna or Global Hawk.
        takeoff_time: UTC takeoff time; a script's own by default.
        mission_name: Flight name; a script's own by default.

    Raises:
        HyPlanValueError: If his planner does not have the aircraft, or one
            of the script's steps, or if HyPlan cannot tell whether a leg
            climbs or descends, which his planner needs to know.
    """
    path = Path(filepath)
    places: dict[str, Place]
    if isinstance(plan, FlightScript):
        takeoff_time = takeoff_time or plan.takeoff_time
        mission_name = mission_name or plan.name
        locations = _Locations(plan)
        steps = _steps_from_script(plan, locations, aircraft)
        places, positions = locations.places, locations.positions
        notes, version = plan.notes, plan.version
        start = plan.start
        if start is not None:
            altitude = start.altitude_msl if isinstance(start, Waypoint) else start.elevation
            heading = start.heading if isinstance(start, Waypoint) else 0.0
            state = (start.latitude, start.longitude,
                     altitude.m_as(ureg.km) if altitude is not None else 0.0, heading)
        hours = 24.0
    else:
        _lait_aircraft(aircraft)
        if len(plan) == 0:
            raise HyPlanValueError("The flight plan is empty.")
        positions, steps = _steps_from_plan(plan)
        places = {name: Place(*where) for name, where in positions.items()}
        notes, version, start = "Written by HyPlan", "0", plan
        first = plan.iloc[0]
        state = (first["start_lat"], first["start_lon"], _km(first["start_altitude"]),
                 _finite(first["start_heading"]))
        hours = float(plan["time_to_segment"].sum()) / 60.0
    body = ["begin locs"]
    for name, place in places.items():
        lat, lon = positions[name]
        body += [
            f"begin {name}", f"type={_quoted(place.kind)}", f"lon={lon:9.4f}", f"lat={lat:8.4f}",
            "oid=''", f"note={_quoted(place.note)}",
            *([f"spec={_quoted(place.formula)}"] if place.formula else []),
            f"end {name}"]
    body += ["end locs", "begin ops"]
    for step, params in steps:
        body.append(f"begin {step}")
        body += [
            f"{key}={_quoted(value)}" if isinstance(value, str) else f"{key}={value:.8g}"
            for key, value in params.items()]
        body.append(f"end {step}")
    body.append("end ops")

    if path.suffix.lower() == ".mflt":
        out = ["begin macro", *body, "end macro"]
    else:
        if start is None or takeoff_time is None:
            raise HyPlanValueError("The flight needs a starting point and a takeoff time.")
        if takeoff_time.tzinfo is not None:
            takeoff_time = takeoff_time.astimezone(datetime.timezone.utc)
        # His files have no seconds.
        takeoff_time += datetime.timedelta(seconds=30)
        _, class_name, type_name, short = _lait_aircraft(aircraft)
        tail = "" if isinstance(aircraft, str) else re.sub(r"\D", "", aircraft.tail_number or "")
        flight_name = re.sub(r"[^\w-]+", "_", mission_name) or "hyplan"
        lines = ", ".join(_quoted(line) for line in notes.splitlines())
        out = [
            "begin flight", f"fltname='{flight_name}'", f"fltversion={_quoted(version or '0')}",
            "time_resolution=5", "ocol=255", "icol=0",
            f"begin flt_ac_{class_name}", f"type='{type_name}'", f"id='{tail}'",
            f"end flt_ac_{class_name}",
            f"begin flt_plan {short} ({short}) {tail}".rstrip(),
            f"takeoff='{takeoff_time:%Y-%m-%dT%H:%M}'", "delta=5",
            # His planner stops the flight here, so leave room.
            f"duration={math.ceil(hours * 1.25 + 1.0)}",
            f"notes=[ {lines} ]" if "\n" in notes else f"notes={_quoted(notes)}",
            "begin init_state",
            f"LAT={state[0]:.4f}", f"LON={state[1]:.4f}", f"ALT={state[2]:.6g}", "TIME=0",
            f"HEADING={state[3]:.1f}", "GSPD=0", "VSPD=0", "STATUS=0",
            *(["WEIGHT=0"] if class_name == "er2" else []), "FUEL=0",
            "end init_state", *body, "end flt_plan", "end flight",
        ]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _quoted(text: Any) -> str:
    """Text in quotes, as his planner writes it: double ones around an apostrophe."""
    text = " ".join(str(text).split("\n"))
    return f"'{text}'" if "'" not in text else '"' + text.replace('"', "&quot;") + '"'


def _lait_aircraft(aircraft: Aircraft | str) -> tuple[str, str, str, str]:
    label = aircraft if isinstance(aircraft, str) else aircraft.aircraft_type
    for entry in _LAIT_AIRCRAFT:
        if label == entry[2] or re.search(re.escape(entry[0]) + r"\b", label, re.IGNORECASE):
            return entry
    raise HyPlanValueError(
        f"Lait's planner has no {label or 'unnamed aircraft'}.  Pass the name of one it has: "
        + ", ".join(a[0] for a in _LAIT_AIRCRAFT) + ".")


# -- scripts -----------------------------------------------------------

def _his_expression(text: str, word: Callable[[str], str]) -> str:
    """The inverse of :func:`_expression`; *word* gives his form of each name."""
    text = text.strip().lstrip("=").strip()
    if re.search(r"\b(between|min|max)\s*\(", text, re.IGNORECASE):
        raise HyPlanValueError(f"{text!r} uses something that Lait's planner does not have")
    text = re.sub(
        r"'([^']*)'|\"([^\"]*)\"|(?<![\w$.])([A-Za-z_]\w*)(?!\w*\s*\()",
        lambda m: word(m[1] or m[2] or m[3] or ""), text)
    text = _rewrite(text, "point", 2, lambda lat, lon: f"POINT({lon}, {lat})")
    # Nautical miles become kilometers.
    text = _rewrite(text, "distance", 2, lambda a, b: f"(DISTANCE({a}, {b})/1.852)")
    text = _rewrite(
        text, "offset", 3, lambda place, nmi, bearing: f"FROM({place}, ({nmi})*1.852, {bearing})")
    for his, ours in (("FROM", "offset_km"), ("DISTANCE", "distance_km"), ("BEARING", "bearing"),
                      ("TRUNCATE", "trunc"), ("ROUND", "round")):
        text = re.sub(rf"\b{ours}\s*\(", f"{his}(", text, flags=re.IGNORECASE)
    return text.replace("**", "^")


class _Locations:
    """The file's locations, under names that his planner accepts."""

    def __init__(self, script: FlightScript):
        self.variables = {
            str(s.get("variable", "")).lstrip("$") for s in script.steps
            if s["do"] in ("set", "for")}
        self.macro = script.start is None
        self.names: dict[str, str] = {}  # HyPlan's, then his
        self.taken: set[str] = set()
        self.places: dict[str, Place] = {}
        self.positions: dict[str, tuple[float, float]] = {}
        moving = [str(s.get("place") or "") for s in script.steps if s["do"] == "set_place"]
        # Names that are fine already come first, so that they stay as they are.
        for name in sorted(
            [*script.places, *moving],
            key=lambda n: (n not in script.places, self._plain(n) != n, self._plain(n) != n.upper()),
        ):
            if self.name(name) is None or name in script.places:
                self.names[name] = self._free(name)
        self.moving = {self.name(name) for name in moving}
        positions = resolve_places(script.places)
        for name, place in script.places.items():
            his = self.names[name]
            formula = f"={self.expression(place.formula)}" if place.formula.strip() else ""
            self.places[his] = Place(
                place.latitude, place.longitude, formula, place.note, place.kind)
            self.positions[his] = positions[name]

    def name(self, text: str) -> str | None:
        """His name for a place; capitals matter only between two alike."""
        if text in self.names:
            return self.names[text]
        return next((his for ours, his in self.names.items() if ours.upper() == text.upper()), None)

    @staticmethod
    def _plain(name: str) -> str:
        name = re.sub(r"\W+", "_", name.upper(), flags=re.ASCII).strip("_")
        return name if name[:1].isalpha() else f"P{name}"

    def _free(self, wish: str) -> str:
        name = plain = self._plain(wish)
        number = 1
        while name in self.taken:
            number += 1
            name = f"{plain}_{number}"
        self.taken.add(name)
        return name

    def add(self, wish: str, lat: float, lon: float) -> str:
        """The name of a position, added to the file if it is not there yet."""
        for name, (a, b) in self.positions.items():
            if name not in self.moving and _GEOD.inv(b, a, lon, lat)[2] < 50.0:
                return name
        name = self._free(wish)
        self.places[name], self.positions[name] = Place(lat, lon), (lat, lon)
        return name

    def word(self, text: str) -> str:
        """A variable or place in one of his expressions."""
        if text in self.variables:
            return f"${text}"
        if text not in self.names and text.lower() in _STATE:
            raise HyPlanValueError(f"Lait's planner does not have {text!r}")
        for name in self.variables:
            if text not in self.names and name.upper() == text.upper():
                return f"${name}"
        return self.name(text) or text

    def expression(self, text: str) -> str:
        return _his_expression(text, self.word)

    def spot(self, text: str) -> dict[str, Any]:
        """``LOC``, or ``LAT`` and ``LON``, for a place given as text."""
        text = text.strip()
        if (name := self.name(text)) is not None:
            return {"LOC": name}
        if text.startswith(("=", "$")) or "(" in text or text in self.variables:
            return {"LOC": f"={self.expression(text)}"}
        pair = [part for part in text.split(",") if part.strip()]
        if len(pair) == 2:
            return {"LAT": _degrees(pair[0], text), "LON": _wrap(_degrees(pair[1], text))}
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9]{3}", text) and text.lower() not in _STATE:
            try:
                airport = Airport(text.upper())
            except HyPlanValueError:
                pass
            else:
                return {"LOC": self.add(text, airport.latitude, airport.longitude)}
        if self.macro and re.fullmatch(r"\w+", text) and text.lower() not in _STATE:
            return {"LOC": text.upper()}  # one of the flight's that it is added to
        raise HyPlanValueError(f"place {text!r} is not defined")


def _directions(
    script: FlightScript, aircraft: Aircraft | str,
) -> tuple[dict[int, set[int]], str]:
    """Whether each step climbs (1), descends (-1) or stays level (0), and any problem.

    The script is flown to find out, as a step in a repeat or after a jump may
    start at different altitudes.
    """
    if script.start is None:
        return {}, "a macro needs a starting point for this; set the script's start"
    # The altitudes come from the steps, so for a name alone another aircraft will do.
    flown = NASA_ER2() if isinstance(aircraft, str) else aircraft
    trial = FlightScript(
        script.name, _within_ceiling(script.steps, flown), script.places, script.start,
        takeoff_time=script.takeoff_time)
    run = trial.fly(flown, partial=True)
    start = script.start
    first = start.altitude_msl if isinstance(start, Waypoint) else start.elevation
    before = first.m_as(ureg.foot) if first is not None else 0.0
    ways: dict[int, set[int]] = {}
    for mark in run.marks:
        rise = mark.altitude_ft - before
        ways.setdefault(mark.step, set()).add((rise > 1.0) - (rise < -1.0))
        before = mark.altitude_ft
    return ways, run.problem or "the flight never gets to this step"


class _Settings:
    """A HyPlan step's settings, in his units."""

    def __init__(
        self, step: dict[str, Any], locations: _Locations, rise: Callable[[], int],
    ):
        self.step, self.locations, self.rise = step, locations, rise
        self.left = {k for k, v in step.items() if v not in (None, "", False)} - {
            "do", "comment", "name"}

    def value(self, key: str, factor: float = 1.0) -> Any:
        self.left.discard(key)
        return self.convert(self.step.get(key), factor)

    def convert(self, value: Any, factor: float = 1.0) -> Any:
        """A number or expression in his units, or None."""
        if value in (None, ""):
            return None
        if not isinstance(value, str):
            return float(value) / factor
        whole = re.fullmatch(r"=?\((.*)\) \* ([\d.e+-]+)", value)
        if whole and _bracketed(whole[1]) and math.isclose(float(whole[2]), factor, rel_tol=1e-6):
            return f"={self.locations.expression(whole[1])}"
        text = self.locations.expression(value)
        return f"={text}" if factor == 1.0 else f"=({text})/{factor:.9g}"

    def spot(self, key: str) -> dict[str, Any] | None:
        """``LOC`` for a named place, or ``LAT`` and ``LON``."""
        self.left.discard(key)
        value = self.step.get(key)
        if value in (None, ""):
            return None
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise HyPlanValueError(f"{key} must be a latitude and a longitude")
            return {"LAT": self.convert(value[0]), "LON": self.convert(value[1])}
        return self.locations.spot(str(value))

    def loc(self, key: str) -> str | None:
        """As :meth:`spot`, for a setting that takes only a location."""
        where = self.spot(key)
        if where is None or "LOC" in where:
            return None if where is None else where["LOC"]
        lon, lat = (
            v.lstrip("=") if isinstance(v, str) else f"{v:.6f}" for v in (where["LON"], where["LAT"]))
        return f"=POINT({lon}, {lat})"

    def corner(self, key: str) -> tuple[Any, Any]:
        """As :meth:`spot`, for settings that take only a latitude and a longitude."""
        where = self.spot(key) or {}
        if "LOC" in where:
            name = where["LOC"].lstrip("=")
            return f"=LAT({name})", f"=LON({name})"
        return where.get("LAT"), where.get("LON")

    def data(self, key: str) -> Any:
        self.left.discard(key)
        return self.step.get(key) or []

    def yes(self, key: str) -> bool:
        self.left.discard(key)
        return bool(self.step.get(key))

    def text(self, key: str) -> str:
        self.left.discard(key)
        return str(self.step.get(key) or "")


def _steps_from_script(
    script: FlightScript, locations: _Locations, aircraft: Aircraft | str,
) -> list[tuple[str, dict[str, Any]]]:
    flown: list[tuple[dict[int, set[int]], str]] = []  # filled when first needed

    def rise(i: int) -> int:
        if not flown:
            flown.append(_directions(script, aircraft))
        ways, problem = flown[0]
        if i not in ways:
            raise HyPlanValueError(f"cannot tell whether it climbs or descends: {problem}")
        if {1, -1} <= ways[i]:
            raise HyPlanValueError("it climbs on one pass and descends on another")
        return sum(ways[i])

    out: list[tuple[str, dict[str, Any]]] = []
    repeats: list[bool] = []  # whether each open repeat is a count
    for i, step in enumerate(script.steps):
        settings = _Settings(step, locations, partial(rise, i))
        try:
            if step["do"] == "repeat":
                times = settings.value("times")
                repeats.append(times is not None)
                out.append(("repeat", {}) if times is None else ("for", {
                    "VARIABLE": f"$LOOP{len(repeats)}", "START": 1.0, "STOP": times, "INC": 1.0}))
                continue
            if step["do"] == "end_repeat":
                until = settings.value("until")
                if (counted := repeats.pop()) and until is not None:
                    raise HyPlanValueError("Lait's planner cannot both count and test")
                out.append(("next", {}) if counted else ("until", {"TEST": until}))
                continue
            writer = _WRITERS.get(step["do"])
            if writer is None:
                raise HyPlanValueError("Lait's planner has no such maneuver")
            written = _home_out(script, locations) if step["do"] == "land" and not step.get("at") \
                else writer(settings)
            if settings.left:
                raise HyPlanValueError(
                    "Lait's planner cannot set " + ", ".join(sorted(settings.left)))
        except HyPlanValueError as e:
            raise HyPlanValueError(f"{script.name} step {i + 1} ({step['do']}): {e}") from e
        out += [(name, {k: v for k, v in params.items() if v is not None})
                for name, params in written]
    if script.finish is not None and not _lands(script):
        out += _home_out(script, locations)
    return out


def _lands(script: FlightScript) -> bool:
    """Whether a script lands by itself."""
    depth, sure, lands = 0, True, False
    for step in script.steps:
        depth += (step["do"] in _BLOCKS) - (step["do"] in _BLOCKS.values())
        if step["do"] == "land":
            lands, sure = True, depth == 0
            if sure:
                break
    if lands and (not sure or any(step["do"] == "go_to" for step in script.steps)):
        raise HyPlanValueError(
            f"{script.name}: it lands at the finish only if no step lands, which Lait's planner "
            "cannot check.  Land outside the repeats and conditions, or remove the finish.")
    return lands


_Written = list[tuple[str, dict[str, Any]]]


def _home_out(script: FlightScript, locations: _Locations) -> _Written:
    """Land at the finish after the last step, or at the departure airport."""
    lands = any(step["do"] == "land" for step in script.steps)
    home = script.start if lands or script.finish is None else script.finish
    if home is None or isinstance(home, Waypoint):
        raise HyPlanValueError("there is no departure airport to land at; say where to land")
    name = locations.add(home.icao_code or "HOME", home.latitude, home.longitude)
    return [("landing_toloc", {"ALT": 0.0, "LOC": name})]


def _speed_out(s: _Settings) -> dict[str, Any]:
    out = {"SPEED": s.value("speed_kt", _KT), "TAS_BOOST": s.value("speed_factor")}
    if s.text("path") == "constant bearing":
        out["PATH_TYPE"] = "rhumb"
    return out


def _turn_out(s: _Settings, usual: str = "") -> dict[str, Any]:
    """Radius and side; *usual* is HyPlan's side where his planner's is the other."""
    side = s.text("direction") or usual
    return {"TURN_RADIUS": s.value("radius_nmi", _NMI), **({side.upper(): 1.0} if side else {})}


def _cruise_out(s: _Settings) -> dict[str, Any]:
    return {"BOOST": s.value("rate_factor")} if s.yes("cruise_climb") else {}


def _takeoff_out(s: _Settings) -> _Written:
    altitude, toward = {"ALT": s.value("altitude_ft", _FT)}, s.loc("toward")
    if s.yes("spiral"):
        return [("takeoff_alt_spiral", altitude)]
    if toward is None:
        return [("takeoff_alt_heading", {"HEADING": s.value("heading"), **altitude})]
    return [("takeoff_alt_towardsloc", {**altitude, "LOC": toward})]


def _land_out(s: _Settings) -> _Written:
    if s.step["at"] == "=here":
        s.left.discard("at")
        return [("landing_alt_spiral", {"ALT": 0.0})]
    where = s.spot("at") or {}
    return [("landing_toloc" if "LOC" in where else "landing_topnt", {"ALT": 0.0, **where})]


def _fly_to_out(s: _Settings) -> _Written:
    where, altitude = s.spot("to") or {}, s.value("altitude_ft", _FT)
    change, cruise = s.text("level_change"), s.yes("cruise_climb")
    extra = {**where, **_speed_out(s), **(_cruise_out(s) if cruise else {})}
    end = "toloc" if "LOC" in where else "topnt"
    if altitude is None:
        return [(f"{'cruise' if cruise else 'stlevel'}_{end}", extra)]
    if change == "gradual":
        return [(f"stnonlevel_{end}_alt", {**extra, "ALT": altitude})]
    if end == "topnt":
        raise HyPlanValueError("changing altitude there needs a named place")
    top = isinstance(altitude, float) and altitude > _TOP_KM - 0.01
    if change == "partial" and (top or altitude == 0.0):  # as far as the leg allows
        return [("asc_toloc", extra) if top else ("desc_toloc", {**extra, "FLOOR": 0.0})]
    way = s.rise()
    if change == "partial":
        if way < 0:
            return [("desc_toloc", {**extra, "FLOOR": altitude})]
        if way > 0:
            return [("asc_toloc", {**extra, "CEILING": altitude})]
        return [("stlevel_toloc", extra)]
    if cruise:
        return [(f"cruise_{'asc' if way > 0 else 'desc'}_toloc", {**extra, "ALT": altitude})]
    if way == 0:
        return [("stlevel_toloc", extra)]
    return [(f"{'ascend' if way > 0 else 'descend'}_toloc_alt", {**extra, "ALT": altitude})]


def _fly_out(s: _Settings) -> _Written:
    cruise, altitude = s.yes("cruise_climb"), s.value("altitude_ft", _FT)
    time, distance, toward = s.value("minutes"), s.value("distance_nmi", _NMI), s.spot("toward")
    extra = {**_speed_out(s), **(_cruise_out(s) if cruise else {})}
    first: _Written = []
    if toward is not None:
        first = [("turn_toloc" if "LOC" in toward else "turn_topnt", toward)]
    if altitude is not None:
        if time is None:
            raise HyPlanValueError("changing altitude over a distance is not possible; give a time")
        return [*first, ("stnonlevel_time_alt", {"TIME": time, "ALT": altitude, **extra})]
    kind = "cruise" if cruise else "stlevel"
    return [*first, (f"{kind}_dist", {"DIST": distance, **extra}) if distance is not None
            else (f"{kind}_time", {"TIME": time, **extra})]


def _vertical_out(s: _Settings) -> _Written:
    way = "ascend" if s.step["do"] == "climb" else "descend"
    by, altitude = s.value("by_ft", _FT), s.value("altitude_ft", _FT)
    return [(f"{way}_by_delta", {"DELTA": by}) if altitude is None and by is not None
            else (f"{way}_alt", {"ALT": altitude})]


def _circle_out(s: _Settings) -> _Written:
    turn = _turn_out(s, "right")
    time, degrees, turns = s.value("minutes"), s.value("degrees"), s.value("turns")
    if s.yes("cruise_climb"):
        if time is None:
            raise HyPlanValueError("a cruise climb in circles must be given as a time")
        return [("circle_climb", {"TIME": time, **turn, "BOOST": s.value("rate_factor")})]
    if time is not None:
        return [("circle_time", {"TIME": time, **turn})]
    if degrees is None and isinstance(turns, str):
        degrees = f"=({turns.lstrip('=')})*360"
    elif degrees is None:
        degrees = 360.0 * (1.0 if turns is None else turns)
    return [("circle_deg", {"DEG": degrees, **turn})]


def _toward_out(s: _Settings) -> _Written:
    where, vertical = s.spot("to") or {}, s.text("vertical")
    way = {"climb": "ascend_", "descend": "descend_"}.get(vertical, "")
    return [(f"{way}turn_{'toloc' if 'LOC' in where else 'topnt'}", {**where, **_turn_out(s)})]


def _crenellate_out(s: _Settings) -> _Written:
    extra = {"N": s.value("times"), "ALT1": s.value("low_ft", _FT), "ALT2": s.value("high_ft", _FT)}
    where = s.spot("to")
    if where is None:
        return [("cren_time", {**extra, "TIME": s.value("minutes")})]
    return [("cren_toloc", {**extra, **where, "FRACTION": s.value("high_share")})]


def _turn_angle_out(s: _Settings) -> _Written:
    angle, radius = s.step.get("angle"), s.value("radius_nmi", _NMI)
    s.left.discard("angle")
    if not isinstance(angle, str):
        return [_his_turn(float(angle or 0.0), radius)]
    for side, (_, pattern) in _TURNS.items():
        found = re.fullmatch(pattern, angle)
        if found and _bracketed(found[1]):
            return [("turn_angle", {
                "ANGLE": s.convert(f"={found[1]}"), "TURN_RADIUS": radius,
                **({side.upper(): 1.0} if side else {})})]
    logger.warning(
        "Lait's planner turns the shorter way, so a turn by %r goes the other way if it is more "
        "than 180 degrees", angle)
    return [("turn_angle", {"ANGLE": s.convert(angle), "TURN_RADIUS": radius})]


def _his_turn(angle: float, radius: float | None) -> tuple[str, dict[str, Any]]:
    """A turn by an angle.  His planner needs the side for the longer way round."""
    side = {"RIGHT" if angle > 0 else "LEFT": 1.0}
    if abs(angle) > 359.9:
        return "circle_deg", {"DEG": abs(angle), "TURN_RADIUS": radius, **side}
    return "turn_angle", {
        "ANGLE": angle, "TURN_RADIUS": radius, **(side if abs(angle) > 179.0 else {})}


def _always_climbs(s: _Settings) -> None:
    if not s.yes("cruise_climb"):
        logger.warning(
            "Lait's planner has no level %s, so it is written as a cruise climb", s.step["do"])


def _orbit_out(s: _Settings) -> _Written:
    lat, lon = s.corner("around")
    _always_climbs(s)
    return [("cruise_circ", {
        "CLAT": lat, "CLON": lon, "RADIUS": s.value("radius_nmi", _NMI),
        "TIME": s.value("minutes"), "EXITLOC": s.loc("exit"), "BOOST": s.value("rate_factor")})]


def _box_out(s: _Settings) -> _Written:
    (south, west), (north, east) = s.corner("southwest"), s.corner("northeast")
    _always_climbs(s)
    return [("cruise_rect", {
        "WESTLON": west, "EASTLON": east, "SOUTHLAT": south, "NORTHLAT": north,
        "TIME": s.value("minutes"), "EXITLOC": s.loc("exit"), "BOOST": s.value("rate_factor")})]


def _place_out(s: _Settings) -> _Written:
    spot = s.spot("at") or {}
    text = str(spot.get("LOC", "")).lstrip("=").strip()
    calls: list[tuple[str, ...]] = [(text, "0", "0")]

    def call(*args: str) -> str:
        calls.append(args)
        return f"FROM({', '.join(args)})"

    # The outermost call comes last; it must be all there is.
    whole = _rewrite(text, "FROM", 3, call)
    base, distance, bearing = calls[-1]
    if not re.fullmatch(r"\$?\w+", base) or (
            len(calls) > 1 and whole != f"FROM({base}, {distance}, {bearing})"):
        raise HyPlanValueError("it must be given as offset(place, distance, bearing)")
    return [("define_loc", {
        "LNAME": s.locations.name(s.text("place")), "LOCBASE": base,
        "HEADING": f"={bearing.strip()}", "DIST": f"={distance.strip()}"})]


_WRITERS: dict[str, Callable[[_Settings], _Written]] = {
    "takeoff": _takeoff_out, "land": _land_out, "fly_to": _fly_to_out, "fly": _fly_out,
    "climb": _vertical_out, "descend": _vertical_out, "circle": _circle_out,
    "turn_toward": _toward_out, "crenellate": _crenellate_out, "orbit": _orbit_out, "box": _box_out,
    "spiral": lambda s: [("spiral_alt", {"ALT": s.value("altitude_ft", _FT), **_turn_out(s, "right")})],
    "turn": _turn_angle_out,
    "turn_to": lambda s: [("turn_heading", {"HEADING": s.value("heading"), **_turn_out(s)})],
    "hold": lambda s: [("stationkeeping", {"TIME": s.value("minutes")})],
    "dive": lambda s: [("cruise_dive_toloc", {
        **(s.spot("to") or {}), "ALT": s.value("altitude_ft", _FT), "TIME": s.value("minutes"),
        "POSITION": 0.5 if s.value("position") is None else s.value("position"), **_cruise_out(s)})],
    "racetrack": lambda s: [("racetrack_loc", {
        **(s.spot("to") or {}), "N": s.value("laps"), "WIDTH": s.value("width_nmi", _NMI),
        **_turn_out(s, "right"), **_speed_out(s)})],
    "set_place": _place_out,
    "follow": lambda s: [
        ("stnonlevel_topnt_alt", {
            "LAT": s.convert(lat), "LON": s.convert(lon), "ALT": s.convert(feet, _FT),
            "TURN_TYPE": "instant", **_speed_out(s)})
        for lat, lon, feet in s.data("route")],
    "set": lambda s: [("define_var", {
        "VARIABLE": f"${s.text('variable').lstrip('$')}", "VALUE": s.value("value")})],
    "for": lambda s: [("for", {
        "VARIABLE": f"${s.text('variable').lstrip('$')}", "START": s.value("start"),
        "STOP": s.value("stop"), "INC": 1.0 if s.value("by") is None else s.value("by")})],
    "end_for": lambda s: [("next", {})],
    "while": lambda s: [("while", {"TEST": s.value("test")})],
    "end_while": lambda s: [("endwhile", {})],
    "if": lambda s: [("if", {"TEST": s.value("test")})],
    "else": lambda s: [("else", {})],
    "end_if": lambda s: [("endif", {})],
    "label": lambda s: [("label", {"LABEL": s.text("label")})],
    "go_to": lambda s: [("goto", {"LABEL": s.text("label")})],
    "note": lambda s: [("comment", {"NOTE": s.text("text")})],
    "stop": lambda s: [("throw_error", {"MESSAGE": s.text("text")})],
    "show": lambda s: [
        ("print_var", {"VARIABLE": f"${s.text('value').lstrip('=$')}"}) if s.step.get("value")
        else ("print_msg", {"MESSAGE": s.text("text")}) if s.step.get("text") else ("print_state", {})],
}


# -- plans -------------------------------------------------------------

def _finite(value: Any, default: float = 0.0) -> float:
    return float(value) if value is not None and math.isfinite(float(value)) else default


def _km(feet: Any) -> float:
    return _finite(feet) * 0.3048 / 1000.0


def _turned(geometry: Any) -> float:
    """Total signed heading change along a track, in degrees (right positive)."""
    if geometry.geom_type != "LineString" or len(geometry.coords) < 3:
        return 0.0
    xy = np.array(geometry.coords)[:, :2]
    azimuth, _, length = _GEOD.inv(xy[:-1, 0], xy[:-1, 1], xy[1:, 0], xy[1:, 1])
    azimuth = np.asarray(azimuth)[np.asarray(length) > 1.0]
    return float(np.sum((np.diff(azimuth) + 180.0) % 360.0 - 180.0))


def _tight_turn(row: Any) -> list[tuple[str, dict[str, Any]]]:
    """Arcs and straights for a leg that ends inside the aircraft's turning circle.

    His planner cannot turn directly toward such a point, for example the
    start of the next flight line when lines are close together.
    """
    geometry = row["geometry"]
    if geometry.geom_type != "LineString" or len(geometry.coords) < 5:
        return []
    xy = np.array(geometry.coords)[:, :2]
    azimuth, _, length = _GEOD.inv(xy[:-1, 0], xy[:-1, 1], xy[1:, 0], xy[1:, 1])
    azimuth, length = np.asarray(azimuth), np.asarray(length) / 1000.0
    change = (np.diff(azimuth) + 180.0) % 360.0 - 180.0
    sides = np.where(np.abs(change) < 0.5, 0, np.sign(change)).astype(int)
    groups: list[list[float]] = []  # side, degrees, km
    for side, degrees, km in zip(
        sides, change, (length[:-1] + length[1:]) / 2.0, strict=True,
    ):
        if groups and groups[-1][0] == side:
            groups[-1][1] += float(degrees)
            groups[-1][2] += float(km)
        else:
            groups.append([int(side), float(degrees), float(km)])
    arcs = [g for g in groups if g[0]]
    if sum(abs(g[1]) for g in arcs) < 30.0:
        return []
    sharpest = max(arcs, key=lambda g: abs(g[1]))
    radius = sharpest[2] / math.radians(abs(sharpest[1]))
    bearing = _GEOD.inv(
        row["start_lon"], row["start_lat"], row["end_lon"], row["end_lat"])[0]
    off = (bearing - _finite(row["start_heading"]) + 180.0) % 360.0 - 180.0
    lon, lat, _ = _GEOD.fwd(
        row["start_lon"], row["start_lat"],
        _finite(row["start_heading"]) + math.copysign(90.0, off), radius * 1000.0)
    if _GEOD.inv(lon, lat, row["end_lon"], row["end_lat"])[2] > radius * 1050.0:
        return []
    # The first and last half-chords belong to the end arcs.
    for g, half in ((groups[0], length[0] / 2.0), (groups[-1], length[-1] / 2.0)):
        g[2] += float(half)
        if g[0]:
            g[1] += g[0] * math.degrees(half / radius)
    return [
        _his_turn(degrees, km / math.radians(abs(degrees)))
        if side else ("stlevel_dist", {"DIST": km})
        for side, degrees, km in groups if km > 0.05
    ]


def _steps_from_plan(
    plan: gpd.GeoDataFrame,
) -> tuple[dict[str, tuple[float, float]], list[tuple[str, dict[str, Any]]]]:
    points: dict[str, tuple[float, float]] = {}
    steps: list[tuple[str, dict[str, Any]]] = []
    rows = [row for _, row in plan.iterrows()]

    def point(lat: float, lon: float) -> str:
        for name, (a, b) in points.items():
            if _GEOD.inv(b, a, lon, lat)[2] < 50.0:
                return name
        name = f"H{len(points) + 1:02d}"
        points[name] = (float(lat), float(lon))
        return name

    def moved_km(row: Any) -> float:
        return float(_GEOD.inv(
            row["start_lon"], row["start_lat"], row["end_lon"], row["end_lat"])[2]) / 1000.0

    def spirals(row: Any) -> bool:
        """Whether an altitude change is flown in circles."""
        flown = _finite(row["distance"]) * 1.852
        return moved_km(row) < 0.9 * flown and (
            moved_km(row) < 0.1 or abs(_turned(row["geometry"])) > 150.0)

    # A plan that starts in the air can have a "takeoff" too, but not from airport height.
    # A spiral takeoff starts with a climb, but a turning one.
    first = rows[0]
    airborne = _finite(first["start_altitude"]) > 15_000.0 or not (
        first["segment_type"] == "takeoff" or (
            first["segment_type"] == "climb" and abs(_turned(first["geometry"])) > 5.0))
    # His landing maneuver covers the whole trip back to the airport.
    last = len(rows)
    while last > 0 and rows[last - 1]["segment_name"] == "Return":
        last -= 1
    lands = last < len(rows)

    def turn_first(row: Any, lat: float, lon: float) -> None:
        """Turn toward a place unless it is already ahead."""
        bearing = _GEOD.inv(row["start_lon"], row["start_lat"], lon, lat)[0]
        off = (bearing - _finite(row["start_heading"]) + 180.0) % 360.0 - 180.0
        if abs(off) > 2.0:
            steps.append(("turn_toloc", {"LOC": point(lat, lon)}))

    i = 0
    while i < last:
        row = rows[i]
        rise = _finite(row["end_altitude"]) - _finite(row["start_altitude"])
        minutes = _finite(row["time_to_segment"])
        kind = row["segment_type"]
        if abs(rise) <= 1.0:
            if moved_km(row) < 0.01:
                if minutes > 0:
                    steps.append(("stationkeeping", {"TIME": minutes}))
            elif kind == "turn":
                angle = _turned(row["geometry"])
                # The heading change between chords misses half a step at each end.
                change = (row["end_heading"] - row["start_heading"]) % 360.0
                angle += (change - angle + 180.0) % 360.0 - 180.0
                radius = _finite(row["distance"]) * 1.852 / math.radians(abs(angle) or 1.0)
                steps.append(_his_turn(angle, radius))
            elif pieces := _tight_turn(row):
                steps.extend(pieces)
            else:
                steps.append((
                    "stlevel_toloc", {"LOC": point(row["end_lat"], row["end_lon"])}))
        elif spirals(row):
            while (
                i + 1 < last and spirals(rows[i + 1])
                and (_finite(rows[i + 1]["end_altitude"])
                     - _finite(rows[i + 1]["start_altitude"])) * rise > 0
            ):
                i += 1
            top = _km(rows[i]["end_altitude"])
            steps.append((
                "spiral_alt" if airborne else "takeoff_alt_spiral", {"ALT": top}))
            airborne = True
        elif kind == "cruise_climb":
            # A steady descent along a leg has this type too.
            goal = {"LOC": point(row["end_lat"], row["end_lon"])}
            steps.append(("cruise_toloc", goal) if rise > 0 else (
                "stnonlevel_toloc_alt", {**goal, "ALT": _km(row["end_altitude"])}))
        elif rise > 0:
            altitude = {"ALT": _km(row["end_altitude"])}
            # Climb toward the end of the whole leg: his climb will be longer
            # or shorter than HyPlan's.
            j = i
            while (
                j + 1 < last and rows[j + 1]["segment_name"] == row["segment_name"]
                and rows[j + 1]["segment_type"] in ("takeoff", "climb", "transit", "loiter")
                and not spirals(rows[j + 1])
            ):
                j += 1
            end = rows[j]["end_lat"], rows[j]["end_lon"]
            if airborne:
                turn_first(row, *end)
                steps.append(("ascend_alt", altitude))
            else:
                steps.append((
                    "takeoff_alt_towardsloc", {**altitude, "LOC": point(*end)}))
                airborne = True
        else:
            altitude = {"ALT": _km(row["end_altitude"])}
            end = row["end_lat"], row["end_lon"]
            # A level run into the descent is the same leg to his planner.
            if (
                i > 0 and steps and steps[-1][0] == "stlevel_toloc"
                and rows[i - 1]["segment_name"] == row["segment_name"]
                and moved_km(rows[i - 1]) > 0.1 * moved_km(row)
            ):
                steps.pop()
                steps.append(("descend_toloc_alt", {"LOC": point(*end), **altitude}))
            else:
                turn_first(row, *end)
                steps.append(("descend_alt", altitude))
        i += 1
    if lands:
        final = rows[-1]
        steps.append((
            "landing_toloc",
            {"ALT": _km(final["end_altitude"]), "LOC": point(final["end_lat"], final["end_lon"])}))
    used = {params["LOC"] for _, params in steps if "LOC" in params}
    return {k: v for k, v in points.items() if k in used}, steps
