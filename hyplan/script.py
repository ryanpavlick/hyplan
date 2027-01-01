"""Flights written as a list of editable steps.

A :class:`FlightScript` holds what :class:`~hyplan.maneuvers.FlightBuilder`
does as data instead of code: waypoints, flight lines, patterns and maneuvers,
with named places, variables, repeats and conditions.  It can be saved,
edited step by step, and flown again with another aircraft::

    script = FlightScript("Survey", start=Airport("KEDW"), takeoff_time=takeoff)
    script.places["A"] = Place(36.0, -119.0)
    script.places["B"] = Place(formula="offset(A, 60, 90)")
    script.steps = [
        {"do": "takeoff", "altitude_ft": 60_000, "toward": "A"},
        {"do": "repeat", "times": 3},
        {"do": "fly_to", "to": "A"},
        {"do": "fly_to", "to": "B"},
        {"do": "end_repeat"},
        {"do": "land"},
    ]
    plan = script.plan(NASA_ER2())

Units are in the key names.  Any number may instead be an expression such as
``"=level + 2000"``; see :data:`STEP_KINDS` for the steps and their settings.
"""

from __future__ import annotations

import ast
import copy
import datetime
import json
import logging
import math
import operator
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pint import Quantity
from pyproj import Geod

from .aircraft import Aircraft
from .airports import Airport, find_nearest_airport
from .exceptions import HyPlanValueError
from .flight_line import FlightLine
from .maneuvers import FlightBuilder
from .moving_lines import _degrees, _headings
from .pattern import Pattern
from .planning import compute_flight_plan
from .units import ureg
from .waypoint import Waypoint

if TYPE_CHECKING:
    import geopandas as gpd

__all__ = [
    "STEP_KINDS",
    "FlightScript",
    "Place",
    "ScriptRun",
    "Setting",
    "StepKind",
    "StepMark",
    "resolve_places",
]

logger = logging.getLogger(__name__)

_GEOD = Geod(ellps="WGS84")
_NMI = 1852.0
_HOME_RADIUS_M = 15_000.0
_MAX_STEPS = 5000
_MAX_TURNS = 500
_FORMAT = "hyplan-script"


# ----------------------------------------------------------------------
# What steps there are
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class Setting:
    """One setting of a step."""

    key: str
    label: str
    kind: str
    """``number``, ``place``, ``text``, ``choice``, ``yes_no``, ``value`` or ``data``."""
    required: bool = False
    choices: tuple[str, ...] = ()
    help: str = ""


@dataclass(frozen=True)
class StepKind:
    """A kind of step, for building menus and forms."""

    do: str
    label: str
    group: str
    settings: tuple[Setting, ...]


def _n(key: str, label: str, required: bool = False, help: str = "") -> Setting:
    return Setting(key, label, "number", required, help=help)


_ALT = _n("altitude_ft", "Altitude (ft)", True)
_NEW_ALT = _n("altitude_ft", "Arrive at altitude (ft)")
_TO = Setting("to", "To", "place", True)
_SPEED = (_n("speed_kt", "True airspeed (kt)"),
          _n("speed_factor", "Speed times", help="1.1 flies 10% faster than usual"))
_CRUISE = (Setting("cruise_climb", "Cruise climb", "yes_no"),
           _n("rate_fpm", "Cruise climb rate (ft/min)"),
           _n("rate_factor", "Climb rate times"))
_RADIUS = _n("radius_nmi", "Turn radius (nmi)")
_SIDE = Setting("direction", "Direction", "choice", choices=("left", "right"))
_CHANGE = Setting(
    "level_change", "Change altitude", "choice", choices=("normal", "gradual", "partial"),
    help="gradual: evenly along the leg; partial: as far as the leg allows")
_VERTICAL = Setting("vertical", "While turning", "choice", choices=("climb", "descend"))
_PATH = Setting("path", "Path", "choice", choices=("great circle", "constant bearing"))
_NAME = Setting("name", "Point name", "text")
_TEST = Setting("test", "Condition", "value", True, help="for example minutes < 300")

_KINDS = (
    StepKind("waypoint", "Waypoint", "HyPlan", (
        Setting("at", "Position", "place", True), _ALT, _NAME,
        _n("heading", "Heading (deg true)", help="blank: along the longer leg"),
        _SPEED[0], _n("hold_min", "Hold (min)"))),
    StepKind("line", "Flight line", "HyPlan", (
        Setting("from", "Start", "place", True), Setting("to", "End", "place", True), _ALT,
        Setting("name", "Line name", "text"), _SPEED[0],
        Setting("description", "Description", "text"),
        Setting("investigator", "Investigator", "text"))),
    StepKind("pattern", "Pattern", "HyPlan", (Setting("pattern", "Pattern", "data", True),)),
    StepKind("takeoff", "Take off", "Takeoff and landing", (
        _ALT, _n("heading", "Heading (deg true)"), Setting("toward", "Toward", "place"),
        Setting("spiral", "Spiral up over the airport", "yes_no"),
        Setting("holds", "Use the aircraft's usual climb holds", "yes_no"))),
    StepKind("land", "Land", "Takeoff and landing", (
        Setting("at", "Airport", "place", help="blank: the departure airport"),)),
    StepKind("fly_to", "Fly to a place", "Straight", (
        _TO, _NEW_ALT, _CHANGE, *_SPEED, *_CRUISE, _PATH, _NAME)),
    StepKind("fly", "Fly straight", "Straight", (
        _n("distance_nmi", "Distance (nmi)"), _n("minutes", "or time (min)"),
        Setting("toward", "First turn toward", "place"),
        _n("altitude_ft", "End at altitude (ft)"), *_SPEED, *_CRUISE, _NAME)),
    StepKind("follow", "Follow a procedure", "Straight", (
        Setting("route", "Route", "data", True, help="[latitude, longitude, altitude_ft] points"),
        *_SPEED)),
    StepKind("climb", "Climb", "Climb and descend", (
        _n("altitude_ft", "To altitude (ft)"), _n("by_ft", "or by (ft)"),
        _n("minutes", "or for (min)"), _n("rate_fpm", "Steady rate (ft/min)"), _NAME)),
    StepKind("descend", "Descend", "Climb and descend", (
        _n("altitude_ft", "To altitude (ft)"), _n("by_ft", "or by (ft)"),
        _n("minutes", "or for (min)"), _n("rate_fpm", "Steady rate (ft/min)"), _NAME)),
    StepKind("spiral", "Spiral", "Climb and descend", (_ALT, _SIDE, _RADIUS, _NAME)),
    StepKind("crenellate", "Step up and down", "Climb and descend", (
        _n("low_ft", "Lower altitude (ft)", True), _n("high_ft", "Upper altitude (ft)", True),
        _n("times", "Times", True), _n("minutes", "Time on each level (min)"),
        Setting("to", "or spread out to a place", "place"),
        _n("high_share", "Share of level flight at the top", help="0 to 1, default 0.5"))),
    StepKind("dive", "Dive on the way to a place", "Climb and descend", (
        _TO, _n("altitude_ft", "Bottom altitude (ft)", True),
        _n("minutes", "Time at the bottom (min)", True),
        _n("position", "Where along the leg", help="0 at the start, 1 at the end"),
        *_CRUISE)),
    StepKind("turn", "Turn", "Turns", (
        _n("angle", "Angle (deg, left is negative)", True), _RADIUS, _VERTICAL, _NAME)),
    StepKind("turn_to", "Turn to a heading", "Turns", (
        _n("heading", "Heading (deg true)", True), _SIDE, _RADIUS, _VERTICAL, _NAME)),
    StepKind("turn_toward", "Turn toward a place", "Turns", (_TO, _SIDE, _RADIUS, _VERTICAL)),
    StepKind("circle", "Circle", "Turns", (
        _n("turns", "Turns"), _n("degrees", "or degrees"), _n("minutes", "or time (min)"),
        _SIDE, _RADIUS, *_CRUISE, _NAME)),
    StepKind("hold", "Hold", "Time on station", (_n("minutes", "Time (min)", True),)),
    StepKind("racetrack", "Racetrack", "Time on station", (
        _TO, _n("laps", "Laps", True), _n("width_nmi", "Width (nmi)", True), _SIDE, *_SPEED)),
    StepKind("orbit", "Circle around a place", "Time on station", (
        Setting("around", "Around", "place", True), _n("radius_nmi", "Radius (nmi)", True),
        _n("minutes", "Time (min)", True), Setting("exit", "Leave toward", "place"),
        *_CRUISE)),
    StepKind("box", "Fly around a box", "Time on station", (
        Setting("southwest", "Southwest corner", "place", True),
        Setting("northeast", "Northeast corner", "place", True),
        _n("minutes", "Time (min)", True), Setting("exit", "Leave toward", "place"), *_CRUISE)),
    StepKind("set", "Set a variable", "Variables and places", (
        Setting("variable", "Variable", "text", True),
        Setting("value", "Value", "value", True))),
    StepKind("set_place", "Define a place", "Variables and places", (
        Setting("place", "Name", "text", True), Setting("at", "Position", "place", True))),
    StepKind("defaults", "Change the usual settings", "Variables and places", (
        *_SPEED, _RADIUS, _n("rate_fpm", "Cruise climb rate (ft/min)"),
        _n("rate_factor", "Climb rate times"), _PATH,
        Setting("clear", "Clear earlier ones first", "yes_no"))),
    StepKind("repeat", "Repeat", "Repeats and conditions", (_n("times", "Times"),)),
    StepKind("end_repeat", "End of repeat", "Repeats and conditions", (
        Setting("until", "Stop when", "value"),)),
    StepKind("for", "Count", "Repeats and conditions", (
        Setting("variable", "Variable", "text", True), _n("start", "From", True),
        _n("stop", "To", True), _n("by", "By"))),
    StepKind("end_for", "End of count", "Repeats and conditions", ()),
    StepKind("while", "While", "Repeats and conditions", (_TEST,)),
    StepKind("end_while", "End of while", "Repeats and conditions", ()),
    StepKind("if", "If", "Repeats and conditions", (_TEST,)),
    StepKind("else", "Otherwise", "Repeats and conditions", ()),
    StepKind("end_if", "End of if", "Repeats and conditions", ()),
    StepKind("label", "Label", "Repeats and conditions", (
        Setting("label", "Label", "text", True),)),
    StepKind("go_to", "Go to a label", "Repeats and conditions", (
        Setting("label", "Label", "text", True),)),
    StepKind("note", "Note", "Notes", (Setting("text", "Note", "text", True),)),
    StepKind("show", "Show a value", "Notes", (
        Setting("text", "Message", "text"), Setting("value", "Value", "value"))),
    StepKind("stop", "Stop with an error", "Notes", (
        Setting("text", "Message", "text", True),)),
)
STEP_KINDS: dict[str, StepKind] = {kind.do: kind for kind in _KINDS}
"""Every step a script can contain, by its ``do`` value."""

_OBJECTS = {"waypoint", "line", "pattern"}
_SILENT = {"note"}
_BLOCKS = {"repeat": "end_repeat", "for": "end_for", "while": "end_while", "if": "end_if"}


# ----------------------------------------------------------------------
# Places and expressions
# ----------------------------------------------------------------------

@dataclass
class Place:
    """A named position, fixed or worked out from other places."""

    latitude: float = math.nan
    longitude: float = math.nan
    formula: str = ""
    """Such as ``offset(A, 60, 90)``: 60 nmi from A on a bearing of 90."""
    note: str = ""
    kind: str = ""


LatLon = tuple[float, float]
_COMPARE: dict[type, Callable[[float, float], bool]] = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
}
_ARITHMETIC: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: math.pow,
}
_MATH: dict[str, Callable[..., float]] = {
    "sin": lambda x: math.sin(math.radians(x)), "cos": lambda x: math.cos(math.radians(x)),
    "tan": lambda x: math.tan(math.radians(x)),
    "arcsin": lambda x: math.degrees(math.asin(x)),
    "arccos": lambda x: math.degrees(math.acos(x)),
    "arctan": lambda x: math.degrees(math.atan(x)),
    "sqrt": math.sqrt, "abs": abs, "trunc": math.trunc,
    "round": lambda x, digits=0.0: round(x, int(digits)) + 0.0, "min": min, "max": max,
}


def _wrap(lon: float) -> float:
    return (lon + 180.0) % 360.0 - 180.0


def _offset(start: LatLon, meters: float, bearing: float) -> LatLon:
    lon, lat, _ = _GEOD.fwd(start[1], start[0], bearing, meters)
    return float(lat), float(lon)


def _inv(a: LatLon, b: LatLon) -> tuple[float, float]:
    """Bearing in degrees and distance in meters."""
    bearing, _, meters = _GEOD.inv(a[1], a[0], b[1], b[0])
    return float(bearing % 360.0), float(meters)


_PLACE_MATH: dict[str, tuple[str, Callable[..., Any]]] = {
    # name: (arguments, p for a place and n for a number; function)
    "offset": ("pnn", lambda p, nmi, bearing: _offset(p, nmi * _NMI, bearing)),
    "offset_km": ("pnn", lambda p, km, bearing: _offset(p, km * 1000.0, bearing)),
    "between": ("ppn", lambda a, b, share: _offset(a, _inv(a, b)[1] * share, _inv(a, b)[0])),
    "point": ("nn", lambda lat, lon: (lat, _wrap(lon))),
    "distance": ("pp", lambda a, b: _inv(a, b)[1] / _NMI),
    "distance_km": ("pp", lambda a, b: _inv(a, b)[1] / 1000.0),
    "bearing": ("pp", lambda a, b: _inv(a, b)[0]),
    "lat": ("p", lambda p: p[0]),
    "lon": ("p", lambda p: p[1]),
}


def evaluate(text: str, look_up: Callable[[str], float | LatLon]) -> float | LatLon:
    """Work out an expression; *look_up* gives the value of each name.

    Raises:
        HyPlanValueError: If it cannot be worked out.
    """
    source = re.sub(r"\$(?=\w)", "", text.strip().lstrip("=").strip())
    source = source.replace("&&", " and ").replace("||", " or ").replace("^", "**")
    # "!" binds tightly, as in C, unlike Python's "not"; so does "~".
    source = re.sub(r"!(?!=)", "~", source).strip()
    fault = HyPlanValueError(f"cannot work out {text!r}")

    def number(node: ast.AST) -> float:
        result = value(node)
        if isinstance(result, tuple):
            raise fault
        return result

    def value(node: ast.AST) -> float | LatLon:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                return look_up(node.value)
            if isinstance(node.value, (int, float)):
                return float(node.value)
        elif isinstance(node, ast.Name):
            return look_up(node.id)
        elif isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
            return float(_ARITHMETIC[type(node.op)](number(node.left), number(node.right)))
        elif isinstance(node, ast.UnaryOp):
            inner = number(node.operand)
            if isinstance(node.op, (ast.Not, ast.Invert)):
                return float(not inner)
            return -inner if isinstance(node.op, ast.USub) else inner
        elif isinstance(node, ast.BoolOp):
            every = isinstance(node.op, ast.And)
            values = (bool(number(v)) for v in node.values)
            return float(all(values) if every else any(values))
        elif isinstance(node, ast.Compare) and all(type(o) in _COMPARE for o in node.ops):
            terms = [number(v) for v in (node.left, *node.comparators)]
            return float(all(
                _COMPARE[type(o)](a, b)
                for o, a, b in zip(node.ops, terms, terms[1:], strict=False)))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            function, args = node.func.id.lower(), [value(a) for a in node.args]
            shape = "".join("p" if isinstance(a, tuple) else "n" for a in args)
            if function in _PLACE_MATH and shape == _PLACE_MATH[function][0]:
                result: float | LatLon = _PLACE_MATH[function][1](*args)
                return result
            if function in _MATH and shape and "p" not in shape:
                return float(_MATH[function](*args))
        raise fault

    try:
        result = value(ast.parse(source, mode="eval").body)
    except (SyntaxError, ArithmeticError, ValueError, TypeError, RecursionError, MemoryError) as e:
        if isinstance(e, HyPlanValueError):
            raise
        raise fault from None
    numbers = result if isinstance(result, tuple) else (result,)
    if not all(isinstance(n, float) and math.isfinite(n) for n in numbers):
        raise fault
    return result


def resolve_places(places: dict[str, Place]) -> dict[str, LatLon]:
    """Positions of all places, working out those defined from others.

    Raises:
        HyPlanValueError: If a formula cannot be worked out, or places are
            defined from each other in a circle.
    """
    done: dict[str, LatLon] = {}
    by_upper = {name.upper(): name for name in places}

    def find(name: str, above: tuple[str, ...]) -> LatLon:
        name = name if name in places else by_upper.get(name.upper(), name)
        if name in done:
            return done[name]
        if name not in places:
            raise HyPlanValueError(f"place {name!r} is not defined")
        place = places[name]
        if not place.formula.strip():
            if not (abs(place.latitude) <= 90 and abs(place.longitude) <= 360):
                raise HyPlanValueError(f"place {name!r} has no position")
            done[name] = place.latitude, _wrap(place.longitude)
        elif name in above:
            raise HyPlanValueError("places defined in a circle: " + " > ".join((*above, name)))
        else:
            try:
                result = evaluate(place.formula, lambda n: find(n, (*above, name)))
            except HyPlanValueError as e:
                raise HyPlanValueError(f"{name}: {e}") if not above else e from None
            if not isinstance(result, tuple):
                raise HyPlanValueError(f"{name}: {place.formula!r} gives a number, not a place")
            done[name] = result
        return done[name]

    for name in places:
        find(name, ())
    return done


# ----------------------------------------------------------------------
# The script
# ----------------------------------------------------------------------

@dataclass
class StepMark:
    """What flying one step did.  A repeated step has one mark each time."""

    step: int
    start_min: float
    end_min: float
    latitude: float
    longitude: float
    altitude_ft: float
    heading: float


@dataclass
class ScriptRun:
    """A script that has been flown with an aircraft."""

    marks: list[StepMark] = field(default_factory=list)
    places: dict[str, LatLon] = field(default_factory=dict)
    variables: dict[str, float | LatLon] = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)
    """Output of ``show`` steps, and notes on steps flown differently."""
    builder: FlightBuilder | None = None
    """The flight; None for a script of only waypoints, lines and patterns, or
    one that could not be started."""
    sequence: list[FlightLine | Waypoint | Pattern] = field(default_factory=list)
    problem: str = ""
    """Why the flight stops early, when flown with ``partial=True``."""
    problem_step: int | None = None
    _plan: gpd.GeoDataFrame | None = None
    _compute: Callable[[], gpd.GeoDataFrame] | None = None

    def plan(self) -> gpd.GeoDataFrame:
        """The flight plan.

        Raises:
            HyPlanValueError: If nothing could be flown.
        """
        if self._plan is None:
            if self._compute is None:
                raise HyPlanValueError(self.problem or "There is nothing to fly.")
            try:
                self._plan = self._compute()
            except HyPlanValueError as e:
                raise HyPlanValueError(self.problem or str(e)) from e
        return self._plan


@dataclass
class FlightScript:
    """A flight as a list of steps."""

    name: str = "Flight"
    steps: list[dict[str, Any]] = field(default_factory=list)
    places: dict[str, Place] = field(default_factory=dict)
    start: Airport | Waypoint | None = None
    """Departure airport, or a waypoint with an altitude to start in the air."""
    finish: Airport | None = None
    """Where to land after the last step, if no step lands."""
    takeoff_time: datetime.datetime | None = None
    notes: str = ""
    version: str = ""

    # -- flying --------------------------------------------------------

    def fly(
        self,
        aircraft: Aircraft,
        *,
        builder: FlightBuilder | None = None,
        wind_speed: Quantity | None = None,
        wind_direction: float | None = None,
        wind_source: Any = None,
        partial: bool = False,
    ) -> ScriptRun:
        """Fly the steps.

        Args:
            aircraft: Aircraft to fly it.
            builder: Add the steps to this flight instead of starting a new
                one, as for a macro.  Its own aircraft and wind are used.
            wind_speed: As for :class:`~hyplan.maneuvers.FlightBuilder`.
            wind_direction: As for ``FlightBuilder``.
            wind_source: As for ``FlightBuilder``.
            partial: If a step cannot be flown, return the flight up to there
                with ``problem`` set, instead of raising an error.  If nothing
                could be flown, ``plan()`` raises the problem.

        Raises:
            HyPlanValueError: If a step cannot be flown.  The message gives
                its number.
        """
        wind = {"wind_speed": wind_speed, "wind_direction": wind_direction,
                "wind_source": wind_source}
        try:
            resolve_places(self.places)
        except HyPlanValueError as e:
            if not partial:
                raise
            return ScriptRun(problem=str(e))
        simple = builder is None and all(
            s.get("do") in _OBJECTS | _SILENT for s in self.steps)
        if simple:
            return _fly_objects(self, aircraft, wind, partial)
        if builder is None:
            try:
                if self.start is None:
                    raise HyPlanValueError(f"{self.name} has no starting point.")
                builder = FlightBuilder(
                    aircraft, self.start, takeoff_time=self.takeoff_time, **wind)
            except HyPlanValueError as e:
                if not partial:
                    raise
                return ScriptRun(problem=str(e))
            return _Runner(self, builder).run(partial)
        runner = _Runner(self, builder)
        if any(w is not None for w in wind.values()):
            runner.warn("the wind given is not used, because the flight added to has its own")
        return runner.run(partial)

    def build(self, aircraft: Aircraft, **kwargs: Any) -> FlightBuilder:
        """Fly the steps and return the builder; see :meth:`fly`."""
        run = self.fly(aircraft, **kwargs)
        if run.builder is None:
            raise HyPlanValueError(
                run.problem or f"{self.name} has only waypoints, lines and patterns; use plan().")
        return run.builder

    def plan(self, aircraft: Aircraft, **kwargs: Any) -> gpd.GeoDataFrame:
        """Fly the steps and compute the flight plan; see :meth:`fly`."""
        return self.fly(aircraft, **kwargs).plan()

    # -- HyPlan objects ------------------------------------------------

    @classmethod
    def from_sequence(
        cls, sequence: Sequence[FlightLine | Waypoint | Pattern], name: str = "Flight",
        **kwargs: Any,
    ) -> FlightScript:
        """A script from what ``compute_flight_plan`` takes."""
        return cls(name, [step_from_object(item) for item in sequence], **kwargs)

    # -- files ---------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """The script as JSON-ready data."""
        start: Any = None
        if isinstance(self.start, Waypoint):
            altitude = self.start.altitude_msl
            start = {
                "latitude": self.start.latitude, "longitude": self.start.longitude,
                "heading": self.start.heading, "name": self.start.name,
                "altitude_ft": None if altitude is None else altitude.m_as(ureg.foot)}
            if self.start.speed is not None:
                start["speed_kt"] = self.start.speed.m_as(ureg.knot)
            if self.start.delay is not None:
                start["hold_min"] = self.start.delay.m_as(ureg.minute)
            if self.start.segment_type:
                start["segment_type"] = self.start.segment_type
        elif self.start is not None:
            start = self.start.icao_code
        return {
            "name": self.name,
            "start": start,
            "finish": self.finish.icao_code if self.finish is not None else None,
            "takeoff_time": self.takeoff_time.isoformat() if self.takeoff_time else None,
            "version": self.version,
            "notes": self.notes,
            "places": {n: place_to_dict(p) for n, p in self.places.items()},
            "steps": copy.deepcopy(self.steps),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlightScript:
        """The inverse of :meth:`to_dict`."""
        start = data.get("start")
        if isinstance(start, dict):
            speed, hold = start.get("speed_kt"), start.get("hold_min")
            start = Waypoint(
                start["latitude"], start["longitude"], float(start.get("heading") or 0.0),
                (start.get("altitude_ft") or 0.0) * ureg.foot, name=start.get("name"),
                speed=(speed * ureg.knot).to("meter/second") if speed else None,
                delay=hold * ureg.minute if hold else None,
                segment_type=start.get("segment_type"))
        elif start:
            start = Airport(start)
        time = data.get("takeoff_time")
        return cls(
            name=data.get("name") or "Flight",
            steps=copy.deepcopy(data.get("steps", [])),
            places={n: place_from_dict(p) for n, p in data.get("places", {}).items()},
            start=start or None,
            finish=Airport(data["finish"]) if data.get("finish") else None,
            takeoff_time=datetime.datetime.fromisoformat(time) if time else None,
            notes=data.get("notes") or "",
            version=str(data.get("version") or ""),
        )

    def save(self, filepath: str | Path) -> None:
        """Write the script to a JSON file."""
        content = {"format": _FORMAT, "format_version": 1, **self.to_dict()}
        Path(filepath).write_text(json.dumps(content, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, filepath: str | Path) -> FlightScript:
        """Read a file written by :meth:`save`."""
        try:
            data = json.loads(Path(filepath).read_text(encoding="utf-8"))
        except ValueError:
            data = None
        if not isinstance(data, dict) or data.get("format") != _FORMAT:
            raise HyPlanValueError(f"{filepath} is not a HyPlan flight script.")
        if data.get("format_version", 1) != 1:
            raise HyPlanValueError(
                f"{filepath} was written by a newer version of HyPlan; update HyPlan to read it.")
        return cls.from_dict(data)


def place_to_dict(place: Place) -> dict[str, Any]:
    """JSON-ready data, without empty fields."""
    return {
        k: v for k, v in asdict(place).items()
        if v != "" and not (isinstance(v, float) and math.isnan(v))}


def place_from_dict(data: dict[str, Any]) -> Place:
    """The inverse of :func:`place_to_dict`."""
    return Place(**{k: v for k, v in data.items() if k in Place.__dataclass_fields__})


def step_from_object(item: FlightLine | Waypoint | Pattern) -> dict[str, Any]:
    """The step that flies a HyPlan object."""
    if isinstance(item, Pattern):
        return {"do": "pattern", "pattern": item.to_dict()}
    ends = (item.waypoint1, item.waypoint2) if isinstance(item, FlightLine) else (item,)
    first = ends[0]
    altitude = first.altitude_msl
    if altitude is None:
        raise HyPlanValueError(f"{getattr(item, 'name', None) or 'A point'} needs an altitude.")
    spots = [[e.latitude, e.longitude] for e in ends]
    step: dict[str, Any] = (
        {"do": "line", "from": spots[0], "to": spots[1]} if isinstance(item, FlightLine)
        else {"do": "waypoint", "at": spots[0]})
    step["altitude_ft"] = round(altitude.m_as(ureg.foot), 3)
    if first.speed is not None:
        step["speed_kt"] = first.speed.m_as(ureg.knot)
    if isinstance(item, FlightLine):
        step.update({k: v for k, v in (
            ("name", item.site_name), ("description", item.site_description),
            ("investigator", item.investigator)) if v})
    else:
        step["heading"] = first.heading
        if item.name:
            step["name"] = item.name
        if item.delay is not None:
            step["hold_min"] = item.delay.m_as(ureg.minute)
        if item.segment_type:
            step["segment_type"] = item.segment_type
    return step


def _airport_near(lat: float, lon: float) -> Airport:
    """The airport at a position, which must be close by."""
    airport = Airport(find_nearest_airport(lat, lon))
    if _inv((lat, lon), (airport.latitude, airport.longitude))[1] > _HOME_RADIUS_M:
        raise HyPlanValueError(f"there is no airport at {lat:.3f}, {lon:.3f}")
    return airport


# ----------------------------------------------------------------------
# Flying
# ----------------------------------------------------------------------

def _float(value: Any, key: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        raise HyPlanValueError(f"{key} must be a number") from None


class _Values:
    """Looks up a step's settings, working out expressions."""

    def __init__(self, places: dict[str, Place]):
        self.positions = resolve_places(places)
        self.variables: dict[str, float | LatLon] = {}
        self.usual: dict[str, Any] = {}
        self.step: dict[str, Any] = {}
        self.state: Callable[[str], float | LatLon | None] = lambda name: None

    def look_up(self, name: str) -> float | LatLon:
        for known in (self.variables, self.positions):
            if name in known:
                return known[name]
        state = self.state(name)
        if state is not None:
            return state
        for known in (self.variables, self.positions):
            for key, value in known.items():
                if key.upper() == name.upper():
                    return value
        state = self.state(name.lower())
        if state is not None:
            return state
        raise HyPlanValueError(f"{name!r} is not defined")

    def place_key(self, name: str) -> str | None:
        """The defined place that *name* means; capitals matter only between two alike."""
        if name in self.positions:
            return name
        return next((key for key in self.positions if key.upper() == name.upper()), None)

    def airport(self, text: str) -> Airport | None:
        """The airport with this code, unless the text means something else."""
        text = text.strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{3}", text) or text.lower() in _STATE \
                or text in self.variables or self.place_key(text) is not None:
            return None
        try:
            return Airport(text.upper())
        except HyPlanValueError:
            return None

    def evaluate(self, text: str) -> float | LatLon:
        try:
            return evaluate(text, self.look_up)
        except HyPlanValueError as e:
            if "cannot work out" in str(e):
                raise
            raise HyPlanValueError(f"cannot work out {text!r}: {e}") from None

    def get(self, key: str) -> Any:
        value = self.step.get(key)
        return self.usual.get(key) if value is None or value == "" else value

    def number(self, key: str, default: float | None = None) -> float | None:
        value = self.get(key)
        if value is None:
            return default
        if isinstance(value, str):
            value = self.evaluate(value)
        number = _float(value, key)
        if not math.isfinite(number):
            raise HyPlanValueError(f"{key} must be a number")
        return number

    def need(self, key: str) -> float:
        value = self.number(key)
        if value is None:
            raise HyPlanValueError(f"{key} is missing")
        return value

    def quantity(self, key: str, unit: Any) -> Quantity | None:
        value = self.number(key)
        return None if value is None else value * unit

    def place(self, key: str) -> LatLon | None:
        value = self.get(key)
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise HyPlanValueError(f"{key} must be a latitude and a longitude")
            lat, lon = (
                self.evaluate(v) if isinstance(v, str) else _float(v, key) for v in value)
            if isinstance(lat, tuple) or isinstance(lon, tuple) or not abs(lat) <= 90 \
                    or not math.isfinite(lon):
                raise HyPlanValueError(f"{key} is not a position")
            return lat, _wrap(lon)
        text = str(value).strip()
        name = self.place_key(text)
        if name is not None:
            return self.positions[name]
        airport = self.airport(text)
        if airport is not None:
            return airport.latitude, airport.longitude
        pair = [part for part in text.split(",") if part.strip()]
        if len(pair) == 2 and not re.search(r"[(=$]", text):
            return _degrees(pair[0], key), _wrap(_degrees(pair[1], key))
        if text.startswith(("=", "$")) or "(" in text or text in self.variables \
                or text.lower() in _STATE:
            found = self.evaluate(text)
            if isinstance(found, tuple):
                return found
            raise HyPlanValueError(f"{text!r} is a number, not a place")
        raise HyPlanValueError(f"place {text!r} is not defined")

    def need_place(self, key: str) -> LatLon:
        value = self.place(key)
        if value is None:
            raise HyPlanValueError(f"{key} is missing")
        return value

    def place_name(self, key: str) -> str | None:
        """The name to give the point reached: the step's own, or the place's."""
        name = self.step.get("name")
        if name:
            return str(name)
        value = self.step.get(key)
        if isinstance(value, str) and re.fullmatch(r"[\w .-]+", value.strip()) \
                and "," not in value:
            return value.strip()
        return None


_STATE = {"here", "altitude_ft", "heading", "minutes"}


def _fly_objects(
    script: FlightScript, aircraft: Aircraft, wind: dict[str, Any], partial: bool,
) -> ScriptRun:
    """Plan a script that has only waypoints, lines and patterns."""
    run = ScriptRun()
    values = _Values(script.places)
    run.places = values.positions
    owners: list[int] = []
    for i, step in enumerate(script.steps):
        if step["do"] in _SILENT:
            continue
        values.step = step
        try:
            run.sequence.append(_object(values))
        except (HyPlanValueError, KeyError, TypeError) as e:
            problem = f"{script.name} step {i + 1} ({step['do']}): {e}"
            if not partial:
                raise HyPlanValueError(problem) from e
            run.problem, run.problem_step = problem, i
            break
        owners.append(i)
    try:
        if not run.sequence:
            raise HyPlanValueError(f"{script.name} has no points yet.")
        _set_headings(run.sequence, [script.steps[i] for i in owners])
        sequence = list(run.sequence)
        takeoff = script.start
        if isinstance(takeoff, Waypoint):
            sequence, takeoff = [takeoff, *sequence], None
        finish = None if run.problem else script.finish
        only = sequence[0] if len(sequence) == 1 and takeoff is None and finish is None else None
        if isinstance(only, Waypoint) and only.delay is None:
            raise HyPlanValueError(f"{script.name} has only one point; add another, or a start.")
        run._plan = compute_flight_plan(
            aircraft, sequence, takeoff_airport=takeoff, return_airport=finish,
            takeoff_time=script.takeoff_time, **wind)
    except HyPlanValueError as e:
        if not partial:
            raise
        run.problem = run.problem or str(e)
        return run
    run.marks = _marks(run._plan, run.sequence, owners, starts_there=script.start is None)
    return run


def _object(values: _Values) -> FlightLine | Waypoint | Pattern:
    step = values.step
    if step["do"] == "pattern":
        try:
            return Pattern.from_dict(step["pattern"])
        except HyPlanValueError:
            raise
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise HyPlanValueError(f"the pattern cannot be read: {e}") from e
    altitude = values.need("altitude_ft") * ureg.foot
    speed = values.quantity("speed_kt", ureg.knot)
    if speed is not None and speed.magnitude <= 0:
        raise HyPlanValueError("speed_kt must be above 0")
    speed = None if speed is None else speed.to("meter/second")
    if step["do"] == "line":
        ends = values.need_place("from"), values.need_place("to")
        bearing, meters = _inv(*ends)
        if meters < 1.0:
            raise HyPlanValueError("the line has no length")
        first, last = (Waypoint(*end, bearing, altitude, speed=speed) for end in ends)
        return FlightLine(
            first, last, site_name=step.get("name"), site_description=step.get("description"),
            investigator=step.get("investigator"))
    hold = values.number("hold_min")
    return Waypoint(
        *values.need_place("at"), values.number("heading", 0.0) or 0.0, altitude,
        name=values.place_name("at"), speed=speed,
        delay=hold * ureg.minute if hold else None, segment_type=step.get("segment_type"))


def _set_headings(items: list[Any], steps: list[dict[str, Any]]) -> None:
    """Give waypoints without a heading one that keeps the longer leg straight."""
    ends: list[tuple[LatLon, int]] = []
    for i, item in enumerate(items):
        if isinstance(item, Waypoint):
            spots = [item]
        elif isinstance(item, FlightLine):
            spots = [item.waypoint1, item.waypoint2]
        else:
            spots = [item.entry_waypoint, item.exit_waypoint]
        ends += [((s.latitude, s.longitude), i) for s in spots]
    for heading, (_, i) in zip(_headings([e[0] for e in ends]), ends, strict=True):
        if isinstance(items[i], Waypoint) and steps[i].get("heading") in (None, ""):
            items[i].heading = heading


def _marks(
    plan: gpd.GeoDataFrame, items: list[Any], owners: list[int], starts_there: bool,
) -> list[StepMark]:
    """Match each object to the plan rows that fly it.

    With *starts_there* the flight begins at the first object.
    """
    rows, clock = [], 0.0
    for row in plan.itertuples():
        rows.append((row, clock, clock + row.time_to_segment))
        clock += row.time_to_segment
    marks, at = [], 0
    if starts_there and isinstance(items[0], Waypoint):  # no row arrives there
        first, done = items[0], 0.0
        assert first.altitude_msl is not None
        if first.delay is not None and rows and rows[0][0].segment_type == "loiter":
            at, done = 1, rows[0][2]
        marks.append(StepMark(
            owners[0], 0.0, done, float(first.latitude), float(first.longitude),
            first.altitude_msl.m_as(ureg.foot), float(first.heading)))
        items, owners, starts_there = items[1:], owners[1:], False
    for item, owner in zip(items, owners, strict=True):
        if isinstance(item, Waypoint):
            parts: list[Any] = [item]
        elif isinstance(item, FlightLine) or item.is_line_based:
            parts = [item] if isinstance(item, FlightLine) else list(item.lines.values())
        else:
            parts = list(item.waypoints)
        here = starts_there and item is items[0] and not isinstance(item, FlightLine) \
            and not item.is_line_based
        if here:  # no row arrives at a pattern's first point either
            parts = parts[1:]
        hits = []
        for part in parts:
            for k in range(at, len(rows)):
                row = rows[k][0]
                if row.segment_type == "flight_line" if isinstance(part, FlightLine) else _inv(
                        (row.end_lat, row.end_lon), (part.latitude, part.longitude))[1] < 100.0:
                    hits.append(k)
                    at = k + isinstance(part, FlightLine)
                    break
        if not hits:
            continue
        # A line's row is the line; a point's row is the leg arriving there.
        begin = 0.0 if here else rows[hits[0]][1 if isinstance(parts[0], FlightLine) else 2]
        last = hits[-1]
        if isinstance(item, Waypoint) and item.delay is not None and last + 1 < len(rows) \
                and rows[last + 1][0].segment_type == "loiter":
            last += 1
        row, _, done = rows[last]
        marks.append(StepMark(
            owner, begin, done, float(row.end_lat), float(row.end_lon),
            float(row.end_altitude), float(row.end_heading)))
    return marks


class _Runner:
    """Flies a script's steps on a FlightBuilder."""

    def __init__(self, script: FlightScript, builder: FlightBuilder):
        self.script = script
        self.steps = script.steps
        self.builder = builder
        self.values = _Values(script.places)
        self.values.state = self.state
        self.run_result = ScriptRun(
            places=self.values.positions, variables=self.values.variables, builder=builder)
        self.seen: set[str] = set()
        self.jumps: dict[int, int] = {}

    def state(self, name: str) -> float | LatLon | None:
        """Values that describe the aircraft now."""
        if name == "minutes":
            return float(self.builder._minutes)
        if name not in _STATE or not self.builder._items:
            return None
        here = self.builder.position
        assert here.altitude_msl is not None
        return {
            "here": (here.latitude, here.longitude), "heading": here.heading,
            "altitude_ft": here.altitude_msl.m_as(ureg.foot),
        }.get(name)

    def _match_blocks(self) -> dict[int, int]:
        """Where each block's start and end lead: start to end, end to start."""
        jumps: dict[int, int] = {}
        open_: list[tuple[str, int]] = []
        enders = {end: begin for begin, end in _BLOCKS.items()}
        for i, step in enumerate(self.steps):
            do = str(step.get("do"))
            if do not in STEP_KINDS:
                self.run_result.problem_step = i
                raise HyPlanValueError(f"{self.script.name} step {i + 1}: there is no step {do!r}.")
            if do in _BLOCKS:
                open_.append((do, i))
            elif do == "else" or do in enders:
                want = ("if", "else") if do in ("else", "end_if") else (enders[do],)
                if not open_ or open_[-1][0] not in want or do == open_[-1][0]:
                    self.run_result.problem_step = i
                    raise HyPlanValueError(
                        f"{self.script.name} step {i + 1}: {do!r} has no start.")
                _, begin = open_.pop()
                jumps[begin] = i
                if do == "else":
                    open_.append((do, i))
                else:
                    jumps[i] = begin
        if open_:
            do, i = open_[-1]
            self.run_result.problem_step = i
            raise HyPlanValueError(f"{self.script.name} step {i + 1}: {do!r} has no end.")
        return jumps

    def run(self, partial: bool) -> ScriptRun:
        result, builder = self.run_result, self.builder
        try:
            self.jumps = self._match_blocks()
        except HyPlanValueError as e:
            if not partial:
                raise
            result.problem, result.builder = str(e), None
            return result
        labels = {
            str(s.get("label", "")).strip().upper(): i
            for i, s in enumerate(self.steps) if s["do"] == "label"}
        counts: dict[int, float] = {}
        taken = i = 0
        try:
            while i < len(self.steps):
                taken += 1
                at, step, before = i, self.steps[i], builder._minutes
                self.values.step = step
                try:
                    if taken > _MAX_STEPS:
                        raise HyPlanValueError("the repeats never end")
                    i = self._control(i, step["do"], counts, labels)
                    if i < 0:
                        self._record(at, before)
                        i = at + 1
                except (HyPlanValueError, KeyError, TypeError) as e:
                    result.problem_step = at
                    raise HyPlanValueError(
                        f"{self.script.name} step {at + 1} ({step['do']}): {e}") from e
            if self.script.finish is not None and builder.return_airport is None and builder._items:
                builder.land(self.script.finish)
        except HyPlanValueError as e:
            if not partial:
                raise
            result.problem = str(e)
        result.sequence = builder.sequence
        result._compute = builder.plan
        return result

    def _record(self, i: int, before: float) -> None:
        builder = self.builder
        if not builder._items:
            return
        last = builder._items[-1]
        if not isinstance(last, Waypoint) or last.altitude_msl is None:
            return
        self.run_result.marks.append(StepMark(
            i, before, builder._minutes, last.latitude, last.longitude,
            last.altitude_msl.m_as(ureg.foot), last.heading))

    def _control(
        self, i: int, do: str, counts: dict[int, float], labels: dict[str, int],
    ) -> int:
        """Carry out step *i*.  Returns the next step, or ``-i - 1`` if it was flown."""
        v, jumps = self.values, self.jumps
        if do == "repeat":
            times = v.number("times")
            if times is None and not self.steps[jumps[i]].get("until"):
                raise HyPlanValueError("give how many times, or when to stop")
            counts[i] = math.inf if times is None else round(times)
            return i + 1 if counts[i] >= 1 else jumps[i] + 1
        if do == "end_repeat":
            begin = jumps[i]
            if begin not in counts:
                raise HyPlanValueError("this repeat was entered from outside")
            counts[begin] -= 1
            until = v.get("until")
            if counts[begin] < 1 or (until is not None and self.test("until")):
                return i + 1
            return begin + 1
        if do == "for":
            name = self.variable()
            start, stop, by = v.need("start"), v.need("stop"), v.number("by", 1.0)
            if not by:
                raise HyPlanValueError("the count never ends")
            v.variables[name] = start
            return i + 1 if (stop - start) / by >= -1e-9 else jumps[i] + 1
        if do == "end_for":
            begin = jumps[i]
            v.step = self.steps[begin]
            name, by = self.variable(), v.number("by", 1.0) or 1.0
            now = v.variables.get(name)
            if now is None:
                raise HyPlanValueError("this count was entered from outside")
            if isinstance(now, tuple):
                raise HyPlanValueError(f"{name} must be a number")
            v.variables[name] = now + by
            return begin + 1 if (v.need("stop") - now - by) / by >= -1e-9 else i + 1
        if do in ("while", "if"):
            return i + 1 if self.test("test") else jumps[i] + 1
        if do == "end_while":
            return jumps[i]
        if do == "else":  # reached from the end of the "if" part
            return jumps[i] + 1
        if do == "go_to":
            label = str(v.get("label") or "").strip().upper()
            if label not in labels:
                raise HyPlanValueError(f"there is no label {v.get('label')!r}")
            return labels[label]
        if do in ("end_if", "label", "note"):
            return i + 1
        getattr(self, f"do_{do}")()
        return -i - 1

    # -- helpers -------------------------------------------------------

    def test(self, key: str) -> bool:
        value = self.values.get(key)
        result = self.values.evaluate(value) if isinstance(value, str) else value
        if result is None or isinstance(result, tuple):
            raise HyPlanValueError(f"{key} must be a condition")
        return bool(result)

    def variable(self) -> str:
        name = str(self.values.get("variable") or "").strip().lstrip("$")
        if not re.fullmatch(r"[A-Za-z_]\w*", name) or name in _STATE:
            raise HyPlanValueError(f"{name!r} cannot be used as a variable name")
        return name

    def warn(self, message: str) -> None:
        if message not in self.seen:
            self.seen.add(message)
            self.run_result.messages.append(message)
            logger.warning("%s: %s", self.script.name, message)

    def altitude(self, key: str = "altitude_ft") -> Quantity:
        return self.values.need(key) * ureg.foot

    def now(self) -> Quantity:
        altitude = self.builder.position.altitude_msl
        assert altitude is not None
        return altitude

    def speed(self, altitude: Quantity | None = None) -> Quantity | None:
        """True airspeed, or None for the aircraft's own.

        *altitude* is where a speed factor applies, by default here.
        """
        speed = self.values.quantity("speed_kt", ureg.knot)
        if speed is not None and speed.magnitude <= 0:
            raise HyPlanValueError("speed_kt must be above 0")
        factor = self.values.number("speed_factor", 1.0)
        if factor is None or factor <= 0:
            raise HyPlanValueError("speed_factor must be above 0")
        if speed is None:
            if factor == 1.0:
                return None
            speed = self.builder.aircraft.cruise_speed_at(
                self.now() if altitude is None else altitude)
        return speed.to("meter/second") * factor

    def radius(self, key: str = "radius_nmi", altitude: Quantity | None = None) -> Quantity | None:
        """The radius, widened if it is too tight for the aircraft."""
        wanted = self.values.number(key)
        if wanted is None:
            return None
        tightest = self.builder._radius(None, altitude) / _NMI
        if wanted < tightest * 0.999:
            self.warn(
                f"a turn radius of {wanted:.1f} nmi is too tight for the "
                f"{self.builder.aircraft.aircraft_type}; using {tightest:.1f} nmi")
        return max(wanted, tightest) * ureg.nautical_mile

    def side(self) -> str | None:
        side = self.values.get("direction")
        return str(side) if side else None

    def cruise_rate(self) -> Quantity | None:
        """Cruise climb rate if this step asks for one and the aircraft can."""
        if not self.values.get("cruise_climb"):
            return None
        rate = self.values.quantity("rate_fpm", ureg.foot / ureg.minute)
        rate = rate if rate is not None else self.builder.aircraft.cruise_climb_rate
        if rate is None:
            self.warn(
                f"{self.builder.aircraft.aircraft_type} has no cruise climb rate, so cruise "
                "climbs are flown level; set a rate to climb")
            return None
        if self.now() >= self.builder.aircraft.service_ceiling:
            return None
        return rate * (self.values.number("rate_factor", 1.0) or 1.0)

    def distance_to(self, where: LatLon) -> float:
        here = self.builder.position
        return _inv((here.latitude, here.longitude), where)[1]

    def go(self, where: LatLon, name: str | None = None) -> None:
        """Fly to a place, unless already there, with this step's cruise settings."""
        if self.distance_to(where) < 50.0:
            return
        rate = self.cruise_rate()
        if rate is not None:
            self.builder.cruise_climb_to(where, rate=rate, speed=self.speed(), name=name)
        else:
            self.builder.fly_to(where, speed=self.speed(), name=name)

    def _airborne(self, toward: LatLon, altitude: Quantity) -> None:
        """Take off if the flight is still on the ground."""
        if not self.builder._items:
            airport = self.builder.takeoff_airport
            if airport is not None and altitude > airport.elevation:
                self.builder.takeoff(altitude, toward=toward)

    # -- HyPlan objects ------------------------------------------------

    def do_waypoint(self) -> None:
        point = _object(self.values)
        assert isinstance(point, Waypoint) and point.altitude_msl is not None
        where = point.latitude, point.longitude
        self._airborne(where, point.altitude_msl)
        if self.distance_to(where) >= 50.0:
            self.builder.fly_to(
                where, altitude=point.altitude_msl, name=point.name,
                speed=self.speed(max(point.altitude_msl, self.now())))
        elif abs((point.altitude_msl - self.now()).m_as(ureg.foot)) > 1.0:
            self.builder.spiral(point.altitude_msl, name=point.name)  # to stay there
        if self.values.step.get("heading") not in (None, ""):
            off = (point.heading - self.builder.position.heading + 180.0) % 360.0 - 180.0
            if abs(off) > 1.0:
                self.warn(
                    "waypoint headings are not used in a flight with maneuvers; each waypoint "
                    "is crossed straight from the one before")
        if point.delay is not None:
            self.builder.hold(point.delay)

    def do_line(self) -> None:
        line = _object(self.values)
        assert isinstance(line, FlightLine)
        line.waypoint1.speed = line.waypoint2.speed = self.speed(line.altitude_msl)
        self._airborne((line.lat1, line.lon1), line.altitude_msl)
        self.builder.add(line)

    def do_pattern(self) -> None:
        pattern = _object(self.values)
        assert isinstance(pattern, Pattern)
        entry = pattern.entry_waypoint
        if entry.altitude_msl is not None:
            self._airborne((entry.latitude, entry.longitude), entry.altitude_msl)
        self.builder.add(pattern)

    # -- takeoff and landing -------------------------------------------

    def do_takeoff(self) -> None:
        self.builder.takeoff(
            self.altitude(), heading=self.values.number("heading"),
            toward=self.values.place("toward"), spiral=bool(self.values.get("spiral")),
            climb_plan="auto" if self.values.get("holds") else None)

    def do_land(self) -> None:
        where, home = self.values.place("at"), self.builder.takeoff_airport
        at = self.values.get("at")
        named = self.values.airport(at) if isinstance(at, str) else None
        if named is not None:
            self.builder.land(named)
        elif where is None:
            self.builder.land()
        elif home is not None and _inv(
            where, (home.latitude, home.longitude))[1] < _HOME_RADIUS_M:
            self.builder.land(home)
        else:
            self.builder.land(_airport_near(*where))

    # -- straight ------------------------------------------------------

    def do_fly_to(self) -> None:
        v, builder = self.values, self.builder
        where, name = v.need_place("to"), v.place_name("to")
        altitude = v.quantity("altitude_ft", ureg.foot)
        if self.distance_to(where) < 50.0 and altitude is None:
            return  # already there
        rate = self.cruise_rate()
        rhumb = v.get("path") == "constant bearing"
        level_change = (v.get("level_change") or "normal") if altitude is not None else "normal"
        if level_change == "partial" and altitude is not None:
            altitude = min(altitude, builder.aircraft.service_ceiling)
        if rhumb:
            if rate is not None:
                builder.fly_rhumb_to(where, cruise_climb_rate=rate, speed=self.speed(), name=name)
                if altitude is not None:
                    self.warn("a constant-bearing cruise climb does not change altitude at its end")
            else:
                if level_change != "normal":
                    self.warn(
                        f"a constant-bearing leg cannot use a {level_change} altitude change; "
                        "it climbs at the start or descends at the end")
                builder.fly_rhumb_to(where, altitude=altitude, speed=self.speed(), name=name)
        elif rate is not None and level_change == "normal":
            builder.cruise_climb_to(
                where, rate=rate, arrive_at=altitude, speed=self.speed(), name=name)
        else:
            if rate is not None:
                self.warn(f"a leg with a {level_change} altitude change does not cruise climb")
            builder.fly_to(
                where, altitude=altitude, speed=self.speed(), level_change=level_change, name=name)

    def do_fly(self) -> None:
        v = self.values
        toward = v.place("toward")
        if toward is not None:
            self.builder.turn_toward(toward)
        length = {"distance": v.quantity("distance_nmi", ureg.nautical_mile),
                  "duration": v.quantity("minutes", ureg.minute)}
        name, rate = v.step.get("name") or None, self.cruise_rate()
        if rate is not None and v.number("altitude_ft") is None:
            self.builder.cruise_climb(rate=rate, speed=self.speed(), name=name, **length)
        else:
            if rate is not None:
                self.warn(
                    "a leg with an end altitude climbs steadily to it, not at the cruise "
                    "climb rate")
            self.builder.fly(
                altitude=v.quantity("altitude_ft", ureg.foot), speed=self.speed(),
                name=name, **length)

    def do_follow(self) -> None:
        try:
            route = [
                (float(lat), _wrap(float(lon)), float(feet) * ureg.foot)
                for lat, lon, feet in self.values.get("route")]
        except (TypeError, ValueError):
            raise HyPlanValueError(
                "route must be a list of [latitude, longitude, altitude_ft]") from None
        self.builder.follow(route, speed=self.speed())

    # -- climbs and descents -------------------------------------------

    def _vertical(self, move: Callable[..., Any], sign: float) -> None:
        v = self.values
        altitude = v.quantity("altitude_ft", ureg.foot)
        by = v.quantity("by_ft", ureg.foot)
        if altitude is None and by is not None:
            altitude = self.now() + sign * by
        # The usual rate is for cruise climbs only.
        rate = None if v.step.get("rate_fpm") in (None, "") else v.quantity(
            "rate_fpm", ureg.foot / ureg.minute)
        move(altitude, duration=v.quantity("minutes", ureg.minute),
             rate=rate, name=v.step.get("name") or None)

    def do_climb(self) -> None:
        self._vertical(self.builder.climb, 1.0)

    def do_descend(self) -> None:
        self._vertical(self.builder.descend, -1.0)

    def do_spiral(self) -> None:
        altitude = self.altitude()
        self.builder.spiral(
            altitude, radius=self.radius(altitude=max(altitude, self.now())),
            direction=self.side() or "right", name=self.values.step.get("name") or None)

    def _change_to(self, altitude: Quantity) -> None:
        if altitude > self.now() + 1.0 * ureg.foot:
            self.builder.climb(altitude)
        elif altitude < self.now() - 1.0 * ureg.foot:
            self.builder.descend(altitude)

    def do_crenellate(self) -> None:
        v, builder = self.values, self.builder
        low, high = self.altitude("low_ft"), self.altitude("high_ft")
        times = round(v.need("times"))
        if times < 1 or low >= high:
            raise HyPlanValueError("give at least one step, and the lower altitude first")
        where, minutes = v.place("to"), v.quantity("minutes", ureg.minute)
        if (where is None) == (minutes is None):
            raise HyPlanValueError("give either the time on each level or a place to fly to")
        if where is None:
            self._change_to(low)
            for _ in range(times):
                builder.fly(duration=minutes, speed=self.speed())
                builder.climb(high)
                builder.fly(duration=minutes, speed=self.speed())
                builder.descend(low)
            return
        share = v.number("high_share", 0.5)
        share = 0.5 if share is None else min(1.0, max(0.0, share))
        builder.turn_toward(where)
        self._change_to(low)
        builder.turn_toward(where)
        for left in range(times, 0, -1):
            total = self.distance_to(where)
            after = total * (left - 1) / left  # how far from the place this step ends
            up = builder._vertical(high)[1]
            level = total - after - up - self._change_length(high, low, where)
            if level < 0:
                raise HyPlanValueError(
                    f"each step needs {(total - after - level) / _NMI:.0f} nmi to climb and "
                    f"descend, but has only {(total - after) / _NMI:.0f} nmi")
            if level * (1.0 - share) > 1.0:
                builder.fly(distance=level * (1.0 - share) * ureg.meter, speed=self.speed())
            builder.climb(high)
            # Only here is it known how far this descent goes in the wind.
            top = self.distance_to(where) - after - builder._vertical(low)[1] - 2.0
            if top > 1.0:
                builder.fly(distance=top * ureg.meter, speed=self.speed())
            if left > 1:
                builder.descend(low)
            else:
                builder.fly_to(
                    where, altitude=low, level_change="partial", name=v.place_name("to"))
        self._check_end(low)

    def _change_length(self, start: Quantity, end: Quantity, where: LatLon) -> float:
        """Meters covered in a climb or descent on the way to a place, with the wind here.

        The heading changes along the way, so this takes the end with the most tailwind.
        """
        builder = self.builder
        here, aircraft = builder.position, builder.aircraft
        u, v = builder._wind_uv(here.latitude, here.longitude, (start + end) / 2.0)
        arrival = _inv(where, (here.latitude, here.longitude))[0] + 180.0
        along = max(
            u * math.sin(math.radians(heading)) + v * math.cos(math.radians(heading))
            for heading in (here.heading, arrival))
        solve = aircraft._climb if end > start else aircraft._descend
        meters = float(solve(
            start, end, wind_along_track=along * ureg.meter / ureg.second)[1].m_as(ureg.meter))
        if meters <= 0:
            raise HyPlanValueError("the headwind is too strong to make progress")
        return meters

    def _check_end(self, altitude: Quantity) -> None:
        """Warn if there was no room to reach the last altitude."""
        if abs((self.now() - altitude).m_as(ureg.foot)) > 10.0:
            self.warn(
                f"this step ends at {self.now().m_as(ureg.foot):,.0f} ft, because there is no "
                f"room to reach {altitude.m_as(ureg.foot):,.0f} ft")

    def do_dive(self) -> None:
        v, builder = self.values, self.builder
        where, bottom = v.need_place("to"), self.altitude()
        builder.turn_toward(where)
        top, total = self.now(), self.distance_to(where)
        if bottom >= top:
            raise HyPlanValueError(
                f"the bottom of the dive must be below {top.m_as(ureg.foot):,.0f} ft")
        minutes = v.need("minutes") * ureg.minute
        down, up = (
            self._change_length(a, b, where) for a, b in ((top, bottom), (bottom, top)))
        level = builder._leg_length(None, minutes, bottom, None)
        spare = total - down - up - level
        if spare < 0:
            raise HyPlanValueError(
                f"the dive needs {(total - spare) / _NMI:.0f} nmi, but the place is only "
                f"{total / _NMI:.0f} nmi away")
        before = spare * min(1.0, max(0.0, v.number("position", 0.5) or 0.0))
        rate = self.cruise_rate()
        if before > 1.0:
            if rate is not None:
                builder.cruise_climb(distance=before * ureg.meter, rate=rate)
            else:
                builder.fly(distance=before * ureg.meter)
        top = self.now()
        builder.descend(bottom)
        builder.fly(duration=minutes)
        if self.distance_to(where) <= builder._vertical(top)[1]:
            builder.fly_to(where, altitude=top, level_change="partial", name=v.place_name("to"))
            self._check_end(top)
        else:
            builder.climb(top)
            self.go(where, v.place_name("to"))

    # -- turns ---------------------------------------------------------

    def _turning(self) -> dict[str, Any]:
        return {"radius": self.radius(), "vertical": self.values.get("vertical") or None}

    def do_turn(self) -> None:
        angle = self.values.need("angle")
        if angle:
            self.builder.turn(
                angle, name=self.values.step.get("name") or None, **self._turning())

    def do_turn_to(self) -> None:
        self.builder.turn_to(
            self.values.need("heading"), direction=self.side(),
            name=self.values.step.get("name") or None, **self._turning())

    def do_turn_toward(self) -> None:
        self.builder.turn_toward(
            self.values.need_place("to"), direction=self.side(), **self._turning())

    def _circles(self, minutes: Quantity, radius_m: float) -> float:
        meters = (self.builder.aircraft.cruise_speed_at(self.now()) * minutes).m_as(ureg.meter)
        return float(meters / (2.0 * math.pi * radius_m))

    def do_circle(self) -> None:
        v, radius = self.values, self.radius()
        turns, degrees = v.number("turns"), v.number("degrees")
        minutes = v.quantity("minutes", ureg.minute)
        if sum(x is not None for x in (turns, degrees, minutes)) > 1:
            raise HyPlanValueError("give only one of turns, degrees and minutes")
        if degrees is not None:
            turns = degrees / 360.0
        elif minutes is not None:
            turns = self._circles(minutes, self.builder._radius(radius))
        if turns is not None and abs(turns) > _MAX_TURNS:
            raise HyPlanValueError(f"more than {_MAX_TURNS} turns")
        self.builder.circle(
            1.0 if turns is None else turns, radius=radius, direction=self.side() or "right",
            climb_rate=self.cruise_rate(), name=v.step.get("name") or None)

    # -- time on station -----------------------------------------------

    def do_hold(self) -> None:
        self.builder.hold(self.values.need("minutes") * ureg.minute)

    def do_racetrack(self) -> None:
        v, builder = self.values, self.builder
        where = v.need_place("to")
        length = self.distance_to(where) * ureg.meter
        half_turn = -180.0 if self.side() == "left" else 180.0
        legs = round(v.need("laps") * 2.0)
        if legs < 1:
            raise HyPlanValueError("laps must be at least 0.5")
        if legs > 2 * _MAX_TURNS:
            raise HyPlanValueError(f"more than {_MAX_TURNS} laps")
        v.step = {**v.step, "radius_nmi": v.need("width_nmi") / 2.0}
        builder.fly_to(where, speed=self.speed(), name=v.place_name("to"))
        for _ in range(legs - 1):
            builder.turn(half_turn, radius=self.radius())
            builder.fly(distance=length, speed=self.speed())

    def do_orbit(self) -> None:
        v, builder = self.values, self.builder
        center = v.need_place("around")
        radius = self.radius()
        assert radius is not None
        meters = radius.m_as(ureg.meter)
        side = self.side() or "right"
        turn = 1.0 if side == "right" else -1.0

        def tangent() -> float:
            """Bearing, from the center, of where the line from here touches the circle."""
            here = builder.position
            bearing, distance = _inv(center, (here.latitude, here.longitude))
            return bearing + turn * math.degrees(math.acos(min(1.0, meters / distance)))

        here = builder.position
        bearing, distance = _inv(center, (here.latitude, here.longitude))
        if distance < 2.0 * meters:  # too near to line up, so move away first
            self.go(_offset(center, 2.5 * meters, bearing))
        for _ in range(3):  # each turn moves the aircraft a little
            builder.turn_toward(_offset(center, meters, tangent()))
        on = tangent() % 360.0
        self.go(_offset(center, meters, on))
        minutes = v.need("minutes") * ureg.minute
        builder.turn_to(on + turn * 90.0)
        turns = self._circles(minutes, meters)
        leave = v.place("exit")
        if leave is not None:  # stop where the exit is ahead
            goal = _inv(center, leave)
            reach = math.degrees(math.acos(min(1.0, meters / max(goal[1], meters))))
            stop = goal[0] - turn * reach
            part = (turn * (stop - on)) % 360.0 / 360.0
            turns = max(0, round(turns - part)) + part
        if turns > 0.003:
            builder.circle(
                turns, radius=radius, direction=side, climb_rate=self.cruise_rate())
        if leave is not None:
            self.go(leave, v.place_name("exit") if not v.step.get("name") else None)

    def do_box(self) -> None:
        v, builder = self.values, self.builder
        (south, west), (north, east) = v.need_place("southwest"), v.need_place("northeast")
        if south >= north:
            raise HyPlanValueError("the northeast corner must be north of the southwest one")
        corners = [(north, west), (north, east), (south, east), (south, west)]
        nearest = min(range(4), key=lambda k: self.distance_to(corners[k]))
        end = builder._minutes + v.need("minutes")
        self.go(corners[nearest])
        k = nearest
        for _ in range(_MAX_STEPS):
            if builder._minutes >= end:
                break
            k = (k + 1) % 4
            self.go(corners[k])
        leave = v.place("exit")
        if leave is not None:
            self.go(leave)

    # -- variables and notes -------------------------------------------

    def do_set(self) -> None:
        value = self.values.get("value")
        if value is None:
            raise HyPlanValueError("value is missing")
        self.values.variables[self.variable()] = (
            self.values.evaluate(value) if isinstance(value, str) else _float(value, "value"))

    def do_set_place(self) -> None:
        name = str(self.values.get("place") or "").strip()
        if not name:
            raise HyPlanValueError("the place needs a name")
        where = self.values.need_place("at")
        self.values.positions[self.values.place_key(name) or name] = where

    def do_defaults(self) -> None:
        if self.values.step.get("clear"):
            self.values.usual.clear()
        self.values.usual.update({
            k: v for k, v in self.values.step.items() if k not in ("do", "clear", "comment")
            and v not in (None, "")})

    def do_show(self) -> None:
        text, value = str(self.values.step.get("text") or ""), self.values.step.get("value")
        if value is not None and value != "":
            result = self.values.evaluate(value) if isinstance(value, str) else value
            shown = (f"{result[0]:.4f}, {result[1]:.4f}" if isinstance(result, tuple)
                     else f"{_float(result, 'value'):g}")
            text = f"{text or value} = {shown}" if not text.endswith(("=", ":")) else f"{text} {shown}"
        elif not text:
            here = self.builder.position
            text = (
                f"{self.builder._minutes:.1f} min: {here.latitude:.4f}, {here.longitude:.4f}, "
                f"{self.now().m_as(ureg.foot):,.0f} ft, heading {here.heading:.0f}")
        self.run_result.messages.append(text)

    def do_stop(self) -> None:
        raise HyPlanValueError(str(self.values.step.get("text") or "stopped"))
