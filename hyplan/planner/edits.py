"""Edits the planner can make to its document.

Each public method of :class:`Edits` is one operation the browser can ask
for.  It changes the document's data and may return ``{"select": [...]}``
with the points to select afterwards.  Distances are nautical miles,
altitudes feet and speeds knots.
"""

from __future__ import annotations

import copy
import csv
import datetime
import math
import re
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point

from ..airports import Airport
from ..exceptions import HyPlanValueError
from ..flight_patterns import glint_arc, polygon, racetrack, rosette, sawtooth, spiral
from ..geometry import magnetic_declination
from ..moving_lines import _degrees, read_moving_lines_pattern
from ..pattern import Pattern
from ..script import (
    _BLOCKS,
    _GEOD,
    STEP_KINDS,
    FlightScript,
    LatLon,
    Setting,
    _inv,
    _offset,
    _wrap,
    evaluate,
    place_from_dict,
    resolve_places,
    step_from_object,
)
from ..sun import sunpos
from ..units import ureg
from ..waypoint import Waypoint
from .document import (
    COLORS,
    PlannerDocument,
    literal,
    new_id,
    rename_in_steps,
    unique,
    utc,
)
from .survey import SurveyEdits, middle

__all__ = ["PATTERN_FORMS", "Edits"]

_NMI = 1852.0
_FT = 0.3048
_RESERVED = {"here", "altitude_ft", "heading", "minutes"}

_L, _A, _N = "length", "altitude", "number"
#: For each pattern: its name and (setting, label, kind, default) in the
#: planner's units.  Lengths are nmi and altitudes ft.
PATTERN_FORMS: dict[str, tuple[str, tuple[tuple[str, str, str, Any], ...]]] = {
    "racetrack": ("Racetrack or parallel legs", (
        ("heading", "Heading (deg true)", _N, 0), ("altitude_msl_m", "Altitude", _A, None),
        ("leg_length_m", "Leg length", _L, 40), ("n_legs", "Legs", _N, 2),
        ("offset_m", "Distance between legs", _L, 10))),
    "rosette": ("Rosette", (
        ("heading", "First heading (deg true)", _N, 0), ("altitude_msl_m", "Altitude", _A, None),
        ("radius_m", "Radius", _L, 20), ("n_lines", "Lines", _N, 3))),
    "polygon": ("Box, polygon or circle", (
        ("heading", "Heading (deg true)", _N, 0), ("altitude_msl_m", "Altitude", _A, None),
        ("radius_m", "Radius", _L, 20), ("n_sides", "Sides", _N, 4),
        ("aspect_ratio", "Length over width", _N, 1))),
    "sawtooth": ("Sawtooth", (
        ("heading", "Heading (deg true)", _N, 0), ("altitude_min_m", "Lowest altitude", _A, None),
        ("altitude_max_m", "Highest altitude", _A, None), ("leg_length_m", "Length", _L, 60),
        ("n_cycles", "Cycles", _N, 2))),
    "spiral": ("Spiral", (
        ("heading", "Heading (deg true)", _N, 0), ("altitude_start_m", "Start altitude", _A, None),
        ("altitude_end_m", "End altitude", _A, None), ("radius_m", "Radius", _L, 5),
        ("n_turns", "Turns", _N, 3), ("direction", "Direction", "side", "right"))),
    "glint_arc": ("Sun glint arc", (
        ("altitude_msl_m", "Altitude", _A, None), ("speed_mps", "Ground speed", "speed", 300),
        ("bank_angle", "Bank angle (deg, blank: from the sun)", _N, None),
        ("bank_direction", "Direction", "side", "right"))),
}
_GENERATORS = {
    "racetrack": racetrack, "rosette": rosette, "polygon": polygon, "sawtooth": sawtooth,
    "spiral": spiral, "glint_arc": glint_arc}
_TO_METRIC = {_L: _NMI, _A: _FT, "speed": _NMI / 3600.0}
_WHOLE = {"n_legs", "n_lines", "n_sides", "n_cycles"}
#: Most legs, sides, cycles or turns of a pattern; more would take very long to plan.
_MOST = 500


def pattern_settings(kind: str, params: dict[str, Any]) -> dict[str, Any]:
    """A pattern's settings in the planner's units."""
    out: dict[str, Any] = {}
    for key, _, unit, _ in PATTERN_FORMS[kind][1]:
        value = params.get(key)
        if isinstance(value, (int, float)) and unit in _TO_METRIC:
            value = round(value / _TO_METRIC[unit], 3)
        out[key] = value if isinstance(value, (int, float, str)) else None
    return out


class Edits(SurveyEdits):
    """Operations on a :class:`~hyplan.planner.document.PlannerDocument`."""

    def __init__(self, document: PlannerDocument):
        self.doc = document

    # -- helpers -------------------------------------------------------

    def _steps(self, flight: str) -> list[dict[str, Any]]:
        return self.doc.flight(flight)["steps"]  # type: ignore[no-any-return]

    def _altitude(self, flight: str, altitude_ft: Any = None) -> Any:
        """The altitude for new points: as given, as the last one, or the usual."""
        if altitude_ft not in (None, ""):
            return altitude_ft
        data = self.doc.flight(flight)
        for step in reversed(data["steps"]):
            value = step.get("altitude_ft")
            if isinstance(value, (int, float)):
                return value
        if data["altitude_ft"]:
            return data["altitude_ft"]
        if isinstance(data["start"], dict) and data["start"].get("altitude_ft"):
            return data["start"]["altitude_ft"]
        ceiling = self.doc.aircraft(data["aircraft"]).service_ceiling.m_as(ureg.foot)
        return math.floor(0.8 * ceiling / 1000.0) * 1000.0

    def _parse(self, ref: str) -> tuple[str, int, str]:
        kind, _, rest = ref.partition(":")
        if kind == "s":
            step, _, key = rest.partition(":")
            return kind, int(step), key
        if kind in ("a", "b"):
            name, _, index = rest.rpartition(":")
            return kind, int(index), name
        return kind, -1, rest

    def _where(self, flight: str | None, ref: str) -> LatLon:
        """Position of a draggable point."""
        kind, i, key = self._parse(ref)
        if kind == "p":
            place = self.doc.data["places"][key]
            if place.get("formula"):
                return self.doc.positions()[key]
            return float(place["latitude"]), float(place["longitude"])
        if kind in ("a", "b"):
            corners = self._annotation(key)["points"] if kind == "a" else self.box(key)["area"]
            return float(corners[i][0]), float(corners[i][1])
        if flight is None:
            raise HyPlanValueError("No flight is chosen.")
        if ref == "start":
            start = self.doc.flight(flight)["start"]
            return float(start["latitude"]), float(start["longitude"])
        step = self._steps(flight)[i]
        if key == "pattern":
            return Pattern.from_dict(step["pattern"])._current_centre()
        where = literal(step.get(key))
        if where is None:
            raise HyPlanValueError("This point cannot be moved by itself.")
        return where

    def _put(self, flight: str | None, ref: str, lat: float, lon: float) -> None:
        if not (math.isfinite(lat) and math.isfinite(lon) and abs(lat) <= 90.0):
            raise HyPlanValueError("That is not a position on the map.")
        lat, lon = round(float(lat), 6), round(_wrap(float(lon)), 6)
        kind, i, key = self._parse(ref)
        if kind == "p":
            place = self.doc.data["places"][key]
            if place.get("formula"):
                raise HyPlanValueError(f"{key} is defined from other places; move those instead.")
            place["latitude"], place["longitude"] = lat, lon
        elif kind == "a":
            self._annotation(key)["points"][i] = [lat, lon]
        elif kind == "b":
            self.box(key)["area"][i] = [lat, lon]
        elif flight is None:
            raise HyPlanValueError("No flight is chosen.")
        elif ref == "start":
            self.doc.flight(flight)["start"].update(latitude=lat, longitude=lon)
        else:
            step = self._steps(flight)[i]
            if key == "pattern":
                step["pattern"] = Pattern.from_dict(step["pattern"]).move_to(lat, lon).to_dict()
            else:
                step[key] = [lat, lon]

    def _chosen(self, flight: str, steps: list[int]) -> list[int]:
        """Step numbers in order, with whole blocks where one end is chosen."""
        all_steps = self._steps(flight)
        chosen = {i for i in steps if 0 <= i < len(all_steps)}
        stack: list[int] = []
        for i, step in enumerate(all_steps):
            do = step.get("do")
            if do in _BLOCKS:
                stack.append(i)
            elif do in _BLOCKS.values() and stack:
                begin = stack.pop()
                if begin in chosen or i in chosen:
                    chosen.update(range(begin, i + 1))
        return sorted(chosen)

    @staticmethod
    def _step_refs(steps: list[dict[str, Any]], first: int) -> list[str]:
        """References of all points of newly added steps."""
        refs = []
        for i, step in enumerate(steps, start=first):
            if step.get("do") == "pattern":
                refs.append(f"s:{i}:pattern")
            elif step.get("do") in STEP_KINDS:
                refs += [f"s:{i}:{s.key}" for s in STEP_KINDS[step["do"]].settings
                         if s.kind == "place" and literal(step.get(s.key))]
        return refs

    # -- steps ---------------------------------------------------------

    def add_steps(
        self, flight: str, steps: list[dict[str, Any]], at: int | None = None,
    ) -> dict[str, Any]:
        """Insert steps before number *at*, or at the end but before landing."""
        steps, mine = copy.deepcopy(steps), self._steps(flight)
        for step in steps:
            kind = STEP_KINDS.get(str(step.get("do")))
            if kind is None:
                raise HyPlanValueError(f"There is no step {step.get('do')!r}.")
            for setting in kind.settings:
                if isinstance(step.get(setting.key), str):
                    step[setting.key] = self._typed(setting, step[setting.key])
            needs_altitude = any(s.key == "altitude_ft" and s.required for s in kind.settings)
            if needs_altitude and step.get("altitude_ft") in (None, ""):
                before = [s["altitude_ft"] for s in steps[:steps.index(step)]
                          if s.get("altitude_ft") not in (None, "")]
                step["altitude_ft"] = before[-1] if before else self._altitude(flight)
        if at is None:
            at = len(mine)
            while at and mine[at - 1].get("do") == "land" and steps[0].get("do") != "land":
                at -= 1
        mine[at:at] = steps
        return {"select": self._step_refs(steps, at), "steps": list(range(at, at + len(steps)))}

    def set_step(self, flight: str, step: int, values: dict[str, Any]) -> None:
        """Change settings of a step; None or blank removes one."""
        target = self._steps(flight)[step]
        if "do" in values and values["do"] not in STEP_KINDS:
            raise HyPlanValueError(f"There is no step {values['do']!r}.")
        kinds = {s.key: s for s in STEP_KINDS[values.get("do", target["do"])].settings}
        for key, value in values.items():
            if isinstance(value, str):
                value = self._typed(kinds.get(key), value)
            if value is None or value == "" or value is False:
                target.pop(key, None)
            else:
                target[key] = value

    def _typed(self, setting: Setting | None, text: str) -> Any:
        """What was typed for a setting, as the document holds it."""
        text = text.strip()
        if setting is not None and text:
            if setting.kind == "number":
                return self._number(text, setting.label)
            if setting.kind == "place":
                return self._place_value(text)
        return text

    @staticmethod
    def _number(text: str, label: str) -> float | str:
        """A number, or an expression that is worked out when flying."""
        try:
            value = float(text.replace(",", ""))
        except ValueError:
            if text.startswith("=") or re.search(r"[A-Za-z$]", text):
                return text if text.startswith("=") else f"={text}"
            raise HyPlanValueError(f"{label}: {text!r} is not a number.") from None
        if not math.isfinite(value):
            raise HyPlanValueError(f"{label}: {text!r} is not a number.")
        return value

    def _place_value(self, text: str) -> Any:
        """A place's name, a formula, or a position typed as coordinates."""
        if text.upper() in (n.upper() for n in self.doc.data["places"]):
            return text
        if re.search(r"[(=$]", text):
            return text if text.startswith("=") else f"={text}"
        where = parse_position(text)
        return list(where) if where else text

    def set_steps(self, flight: str, steps: list[int], values: dict[str, Any]) -> None:
        """Change the same settings of several steps, where they have them."""
        mine = self._steps(flight)
        for i in steps:
            keys = {s.key for s in STEP_KINDS[mine[i]["do"]].settings} | {"comment"}
            self.set_step(flight, i, {k: v for k, v in values.items() if k in keys})

    def delete(
        self, flight: str | None = None, refs: list[str] | None = None,
        steps: list[int] | None = None,
    ) -> dict[str, Any]:
        """Delete points, places, annotations or steps."""
        gone = set(steps or [])
        corners: dict[str, set[int]] = {}
        boxes: dict[str, set[int]] = {}
        places = []
        for ref in refs or []:
            kind, i, key = self._parse(ref)
            if kind == "s":
                gone.add(i)
            elif kind == "a":
                corners.setdefault(key, set()).add(i)
            elif kind == "p":
                places.append(key)
            elif kind == "b":
                boxes.setdefault(key, set()).add(i)
        # Steps first: drawing a box again changes the numbers of later steps.
        if gone and flight is not None:
            whole = self._chosen(flight, sorted(gone))
            data = self.doc.flight(flight)
            data["steps"] = [s for i, s in enumerate(data["steps"]) if i not in whole]
        for key, indexes in corners.items():
            note = self._annotation(key)
            left = [p for i, p in enumerate(note["points"]) if i not in indexes]
            if len(left) < (3 if note["kind"] == "area" else 1):
                self.doc.data["annotations"].remove(note)
            else:
                note["points"] = left
        for key, indexes in boxes.items():
            box = self.box(key)
            left = [p for i, p in enumerate(box["area"]) if i not in indexes]
            if len(left) < 3:
                self.delete_box(key)
            else:
                box["area"] = left
                self.redraw_box(key)
        # Places last and together, as the steps or another of them may use one.
        if places:
            self.delete_places(places)
        return {"select": [], "steps": []}

    def reorder(self, flight: str, steps: list[int], to: int) -> dict[str, Any]:
        """Move steps so that they start before number *to*."""
        mine, chosen = self._steps(flight), self._chosen(flight, steps)
        moved = [mine[i] for i in chosen]
        to -= sum(i < to for i in chosen)
        rest = [s for i, s in enumerate(mine) if i not in chosen]
        rest[to:to] = moved
        self.doc.flight(flight)["steps"] = rest
        return {"steps": list(range(to, to + len(moved)))}

    def duplicate(self, flight: str, steps: list[int]) -> dict[str, Any]:
        """Copy steps to just after the last of them."""
        chosen = self._chosen(flight, steps)
        if not chosen:
            return {}
        copies = _unboxed([self._steps(flight)[i] for i in chosen])
        return self.add_steps(flight, copies, chosen[-1] + 1)

    def wrap(
        self, flight: str, steps: list[int], kind: str = "repeat",
        values: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Put a repeat, count or condition around steps."""
        chosen = self._chosen(flight, steps)
        if not chosen or kind not in _BLOCKS:
            raise HyPlanValueError("Choose the steps first.")
        first, last = chosen[0], chosen[-1]
        mine = self._steps(flight)
        mine.insert(last + 1, {"do": _BLOCKS[kind]})
        mine.insert(first, {"do": kind})
        self.set_step(flight, first, values or {})
        return {"steps": [first]}

    def reverse(self, flight: str, steps: list[int] | None = None) -> dict[str, Any]:
        """Fly the chosen steps, or all, in the opposite order and direction."""
        mine = self._steps(flight)
        movable = [i for i, s in enumerate(mine) if s["do"] in ("waypoint", "line", "pattern",
                                                                "fly_to")]
        chosen = [i for i in (steps or movable) if i in movable]
        if steps and len(chosen) == 1 and mine[chosen[0]]["do"] == "line":
            pass
        elif len(chosen) < 2:
            raise HyPlanValueError("Choose at least two points to reverse.")
        turned = [copy.deepcopy(mine[i]) for i in reversed(chosen)]
        for step in turned:
            if step["do"] == "line":
                step["from"], step["to"] = step["to"], step["from"]
            elif isinstance(step.get("heading"), (int, float)):
                step["heading"] = (step["heading"] + 180.0) % 360.0
        for i, step in zip(chosen, turned, strict=True):
            mine[i] = step
        return {"steps": chosen}

    # -- positions -----------------------------------------------------

    def move(self, refs: list[str], to: list[list[float]], flight: str | None = None) -> None:
        """Put points at new positions."""
        for ref, (lat, lon) in zip(refs, to, strict=True):
            self._put(flight, ref, lat, lon)
        self._redraw(refs)

    def _redraw(self, refs: list[str]) -> None:
        """Draw the lines of flight boxes whose corners moved."""
        for box in {self._parse(ref)[2] for ref in refs if ref.startswith("b:")}:
            self.redraw_box(box)

    def set_position(self, ref: str, text: str, flight: str | None = None) -> None:
        """Put a point where the text says: coordinates, a place or an airport."""
        self._put(flight, ref, *self.find(text))
        self._redraw([ref])

    def find(self, text: str) -> LatLon:
        """A position from coordinates, a place's name or an airport code."""
        known = {n.upper(): p for n, p in self.doc.positions().items()}
        if text.strip().upper() in known:
            return known[text.strip().upper()]
        where = parse_position(text)
        if where is None and re.search(r"[(]", text):
            def look_up(name: str) -> LatLon:
                if name.upper() not in known:
                    raise HyPlanValueError(f"There is no place {name!r}.")
                return known[name.upper()]

            found = evaluate(text, look_up)
            where = found if isinstance(found, tuple) else None
        if where is None:
            try:
                airport = Airport(text.strip().upper())
            except HyPlanValueError:
                raise HyPlanValueError(f"{text!r} is not a position, place or airport.") from None
            return airport.latitude, airport.longitude
        return where

    def shift(
        self, refs: list[str], distance_nmi: float, bearing: float, flight: str | None = None,
    ) -> None:
        """Move points by a distance along a bearing."""
        for ref in refs:
            self._put(flight, ref, *_offset(
                self._where(flight, ref), float(distance_nmi) * _NMI, float(bearing)))
        self._redraw(refs)

    def rotate(
        self, refs: list[str], angle: float, about: str | None = None, flight: str | None = None,
    ) -> None:
        """Turn points clockwise about one of them, or about their middle."""
        spots = {ref: self._where(flight, ref) for ref in refs}
        around = self._where(flight, about) if about else middle([list(s) for s in spots.values()])
        for ref, where in spots.items():
            bearing, meters = _inv(around, where)
            kind, i, key = self._parse(ref)
            if kind == "s" and key == "pattern" and flight is not None:
                step = self._steps(flight)[i]
                step["pattern"] = Pattern.from_dict(step["pattern"]).rotate(float(angle)).to_dict()
            elif flight is not None and (ref == "start" or (kind == "s" and key == "at")):
                turning = self.doc.flight(flight)["start"] if ref == "start" else self._steps(flight)[i]
                if isinstance(turning.get("heading"), (int, float)):
                    turning["heading"] = (turning["heading"] + float(angle)) % 360.0
            if meters > 1.0:
                self._put(flight, ref, *_offset(around, meters, bearing + float(angle)))
        for box in {self._parse(ref)[2] for ref in refs if ref.startswith("b:")}:
            turned = self.box(box)
            if isinstance(turned["heading"], (int, float)):
                turned["heading"] = (turned["heading"] + float(angle)) % 360.0
        self._redraw(refs)

    def snap(
        self, refs: list[str], flight: str | None = None, to: str | None = None,
    ) -> None:
        """Move points onto the nearest track: of *to*, or of any other flight."""
        mine = self.doc.flight(flight)["id"] if flight else None
        tracks = []
        for other in self.doc.flights:
            only_notes = all(r.startswith("a:") for r in refs)
            wanted = other["id"] == self.doc.flight(to)["id"] if to else (
                only_notes or other["id"] != mine)
            flown = self.doc.flown(other["id"]) if wanted else None
            if flown is not None and flown.flight is not None:
                tracks.append(flown.flight._knots[:, 1:3])
        if not tracks:
            raise HyPlanValueError("There is no other flight to snap to.")
        for ref in refs:
            self._put(flight, ref, *nearest_on_tracks(self._where(flight, ref), tracks))
        self._redraw(refs)

    def add_by_distance(
        self, flight: str, bearing: float, distance_nmi: float | None = None,
        minutes: float | None = None, reference: str = "true", altitude_ft: Any = None,
        name: str = "", after: int | None = None, speed_kt: float | None = None,
    ) -> dict[str, Any]:
        """Add a waypoint at a distance, or flying time, and bearing.

        Args:
            flight: The flight.
            bearing: Degrees clockwise from *reference*.
            distance_nmi: Distance, or give *minutes*.
            minutes: Flying time at the speed of the leg before.
            reference: ``true``, ``magnetic``, ``track`` (the last leg's
                direction) or ``sun`` (toward the sun when there).
            altitude_ft: Altitude; by default as before.
            name: Name for the point.
            after: Step to measure from; the last by default.
            speed_kt: Speed for *minutes*; by default as on the leg before.
        """
        last = self._last(flight, after)
        zero = {"true": 0.0, "track": last["course"], "sun": last["sun"]}.get(reference)
        if reference == "magnetic":
            zero = magnetic_declination(*last["where"])
        if zero is None:
            raise HyPlanValueError(f"The {reference} direction is not known here.")
        length, time = _optional(distance_nmi), _optional(minutes)
        if length is None:
            if time is None:
                raise HyPlanValueError("Give a distance or a time.")
            length = time * (_optional(speed_kt) or last["speed"]) / 60.0
        where = _offset(last["where"], length * _NMI, zero + float(bearing))
        step = {"do": "waypoint", "at": [round(where[0], 6), round(where[1], 6)],
                "altitude_ft": self._altitude(flight, altitude_ft)}
        if name:
            step["name"] = name
        return self.add_steps(flight, [step], None if after is None else after + 1)

    def _last(self, flight: str, after: int | None) -> dict[str, Any]:
        """Where a step leaves the aircraft: position, course, sun and speed."""
        flown = self.doc.flown(flight)
        rows = [r for r in self.doc.describe_flight(flight)["rows"] if r["lat"] is not None]
        steps = [r for r in rows if r["step"] is not None]
        if after is not None:
            steps = [r for r in steps if r["step"] <= after] or rows[:1]
        elif not steps:
            steps = rows[:1]
        if not steps:
            raise HyPlanValueError("Add a first point, or choose where the flight starts.")
        row = steps[-1]
        data = self.doc.flight(flight)
        where = row["lat"], row["lon"]
        if row["step"] is not None and flown.run is not None:
            # A pattern's row is at its middle, and a maneuver's where it ended the first time.
            do = data["steps"][row["step"]]["do"]
            if do == "pattern" or (do not in ("waypoint", "line") and "lat" not in row["edit"]):
                ends = [m for m in flown.run.marks if m.step == row["step"]]
                if ends:
                    where = ends[-1].latitude, ends[-1].longitude
        speed = row.get("ground_kt")
        aircraft = self.doc.aircraft(data["aircraft"])
        if not speed:
            speed = aircraft.cruise_speed_at(
                float(self._altitude(flight)) * ureg.foot).m_as(ureg.knot)
        sun = row.get("sun_azimuth")
        if sun is None and data["takeoff_time"]:
            when = utc(datetime.datetime.fromisoformat(data["takeoff_time"]))
            sun = float(sunpos(when, *where)[0])
        before = rows[:rows.index(row)]
        course = row.get("course")
        if course is None and before:
            course = _inv((before[-1]["lat"], before[-1]["lon"]), where)[0]
        return {"where": where, "course": course, "sun": sun,
                "speed": speed, "altitude_ft": row["alt_ft"]}

    def paste_rows(self, flight: str, text: str, at: int | None = None) -> dict[str, Any]:
        """Add waypoints from rows of text: name, latitude, longitude, altitude (ft)."""
        steps = []
        for name, where, rest in read_positions(text):
            step: dict[str, Any] = {"do": "waypoint", "at": list(where)}
            if name:
                step["name"] = name
            if rest:
                feet = _altitude_cell(name or f"{where[0]:g}, {where[1]:g}", rest)
                if feet is not None:
                    step["altitude_ft"] = feet
            steps.append(step)
        return self.add_steps(flight, steps, at)

    # -- lines and patterns --------------------------------------------

    def add_pattern(
        self, flight: str, kind: str, center: list[float], settings: dict[str, Any],
        name: str = "", at: int | None = None,
    ) -> dict[str, Any]:
        """Add one of HyPlan's flight patterns."""
        pattern = self._pattern(flight, kind, center, settings, name)
        return self.add_steps(flight, [{"do": "pattern", "pattern": pattern.to_dict()}], at)

    def set_pattern(
        self, flight: str, step: int, settings: dict[str, Any], name: str = "",
    ) -> None:
        """Change a pattern's settings.  Those the form does not show are kept."""
        target = self._steps(flight)[step]
        old = Pattern.from_dict(target["pattern"])
        if old.kind not in PATTERN_FORMS:
            raise HyPlanValueError(f"There is no pattern {old.kind!r}.")
        shown = pattern_settings(old.kind, old.params)
        changed = {k for k, v in settings.items() if k in shown and v != shown[k]
                   and not (v in (None, "") and shown[k] is None)}
        if changed:
            made = self._pattern(
                flight, old.kind, list(old._current_centre()), {**shown, **settings}, old.name)
            values = {k: made.params.get(k) for k in changed}
            if old.kind == "racetrack":
                # Lists with one value for each leg end when that value or the number changes.
                if changed & {"altitude_msl_m", "n_legs"}:
                    values["altitudes_m"] = None
                if "altitude_msl_m" in changed:
                    values["stack_altitudes_m"] = None
                if "n_legs" in changed and isinstance(old.params.get("offset_m"), list):
                    values["offset_m"] = made.params["offset_m"]
            elif old.kind == "rosette" and changed & {"heading", "n_lines"}:
                values["angles"] = None
            elif old.kind == "glint_arc":
                values["observation_datetime"] = made.params["observation_datetime"]
            old = old.regenerate(**values)
        old.name = name or old.name
        target["pattern"] = old.to_dict()

    def _pattern(
        self, flight: str, kind: str, center: list[float], settings: dict[str, Any], name: str,
    ) -> Pattern:
        if kind not in PATTERN_FORMS:
            raise HyPlanValueError(f"There is no pattern {kind!r}.")
        names = {"altitude_msl_m": "altitude", "leg_length_m": "leg_length", "offset_m": "offset",
                 "radius_m": "radius", "altitude_min_m": "altitude_min",
                 "altitude_max_m": "altitude_max", "altitude_start_m": "altitude_start",
                 "altitude_end_m": "altitude_end", "speed_mps": "speed"}
        given: dict[str, Any] = {}
        for key, label, unit, default in PATTERN_FORMS[kind][1]:
            value = settings.get(key)
            if value in (None, ""):
                value = self._altitude(flight) if unit == _A else default
            if value is None:
                continue
            if unit == "side":
                given[key] = value
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise HyPlanValueError(f"{label}: {value!r} is not a number.") from None
            if not math.isfinite(number):
                raise HyPlanValueError(f"{label}: {value!r} is not a number.")
            if (key in _WHOLE or key == "n_turns") and number > _MOST:
                raise HyPlanValueError(f"{label}: give no more than {_MOST}.")
            if key in _WHOLE:
                given[key] = int(number)
            elif unit in _TO_METRIC:
                given[names.get(key, key)] = number * _TO_METRIC[unit]
            else:
                given[key] = number
        if kind == "glint_arc":
            data = self.doc.flight(flight)
            if not data["takeoff_time"]:
                raise HyPlanValueError("Set the takeoff time first; the sun depends on it.")
            given["observation_datetime"] = utc(
                datetime.datetime.fromisoformat(data["takeoff_time"]))
        pattern: Pattern = _GENERATORS[kind](
            center=(float(center[0]), float(center[1])), name=name or None, **given)  # type: ignore[operator]
        return pattern

    def explode(self, flight: str, step: int) -> dict[str, Any]:
        """Turn a pattern into separate lines or waypoints."""
        target = self._steps(flight)[step]
        items = Pattern.from_dict(target["pattern"]).elements()
        steps = [step_from_object(item) for item in items]
        for new in steps:
            for key in ("at", "from", "to"):
                if key in new:
                    new[key] = [round(v, 6) for v in new[key]]
        self._steps(flight)[step:step + 1] = steps
        return {"select": self._step_refs(steps, step)}

    def add_moving_lines_pattern(
        self, flight: str, text: str, filename: str, values: dict[str, Any],
        metric_distance: bool = True, metric_altitude: bool = False, at: int | None = None,
    ) -> dict[str, Any]:
        """Add the waypoints of a Moving Lines ``flt_module`` file."""
        saved = read_moving_lines_pattern(filename, text)
        last = self._last(flight, None if at is None else at - 1)
        lat, lon = last["where"]
        height = float(last["altitude_ft"] or self._altitude(flight))
        start = Waypoint(lat, lon, 0.0, height * ureg.foot)
        points = saved.waypoints(
            start, {k: float(v) for k, v in values.items() if v not in (None, "")},
            sun_azimuth=last["sun"] or 0.0, speed_kt=last["speed"],
            metric_distance=metric_distance, metric_altitude=metric_altitude)
        steps, before = [], start
        for point in points:
            new = step_from_object(point)
            near = _inv((before.latitude, before.longitude), (point.latitude, point.longitude))
            if near[1] < 1.0 and before.altitude_msl == point.altitude_msl:
                continue
            new.pop("heading")  # worked out again, so that the points can be moved
            new["at"] = [round(v, 6) for v in new["at"]]
            new["altitude_ft"] = round(new["altitude_ft"])
            steps.append(new)
            before = point
        return self.add_steps(flight, steps, at)

    # -- places --------------------------------------------------------

    def add_place(
        self, name: str = "", position: str | list[float] = "", formula: str = "",
        note: str = "", kind: str = "",
    ) -> dict[str, Any]:
        """Add a named place, fixed or worked out from others."""
        name = self._place_name(name or self._free_name("P1"))
        place: dict[str, Any] = {}
        if formula.strip():
            place["formula"] = formula.strip().lstrip("=").strip()
        else:
            where = self.find(position) if isinstance(position, str) else position
            place["latitude"], place["longitude"] = (
                round(float(where[0]), 6), round(_wrap(float(where[1])), 6))
        place.update({k: v for k, v in (("note", note), ("kind", kind)) if v})
        self.doc.data["places"][name] = place
        self._check_places()
        return {"select": [f"p:{name}"]}

    def _free_name(self, name: str) -> str:
        """*name*, or *name_2*, *name_3*, ... if a place has it."""
        return unique(name, self.doc.data["places"], "_")

    def _place_name(self, name: str, old: str | None = None) -> str:
        name = name.strip()
        if not re.fullmatch(r"\w[\w-]*", name) or name[0].isdigit():
            raise HyPlanValueError(
                f"{name!r} cannot be a place's name; use a letter, then letters, digits, _ or -.")
        if name.lower() in _RESERVED:
            raise HyPlanValueError(f"{name!r} already has a meaning in expressions.")
        others = {n.upper() for n in self.doc.data["places"] if n != old}
        if name.upper() in others:
            raise HyPlanValueError(f"There is already a place named {name}.")
        return name

    def _check_places(self) -> None:
        resolve_places({n: place_from_dict(p) for n, p in self.doc.data["places"].items()})

    def set_place(self, name: str, values: dict[str, Any]) -> dict[str, Any]:
        """Change a place.  Renaming it keeps every flight and formula working."""
        places = self.doc.data["places"]
        place = places[name]
        new = name
        if values.get("name") and values["name"] != name:
            new = self._place_name(values["name"], name)
            self.doc.data["places"] = {new if n == name else n: p for n, p in places.items()}
            for other in self.doc.data["places"].values():
                if other.get("formula"):
                    other["formula"] = rename_in_steps(
                        [{"do": "fly_to", "to": f"={other['formula']}"}], name, new)[0]["to"][1:]
            for flight in self.doc.flights:
                for held in (flight, *flight["versions"]):
                    held["steps"] = rename_in_steps(held["steps"], name, new)
            self.doc.data["macros"] = {
                key: rename_in_steps(steps, name, new)
                for key, steps in self.doc.data["macros"].items()}
        for key in ("note", "kind"):
            if key in values:
                place[key] = values[key]
        formula = str(values.get("formula") or "").strip().lstrip("=").strip()
        if formula:
            place["formula"] = formula
            place.pop("latitude", None)
            place.pop("longitude", None)
        elif "position" in values or "formula" in values:
            text = str(values.get("position") or "")
            where = self.find(text) if text else self.doc.positions()[new]
            place.pop("formula", None)
            place["latitude"], place["longitude"] = round(where[0], 6), round(_wrap(where[1]), 6)
        self._check_places()
        return {"select": [f"p:{new}"]}

    def delete_places(self, names: list[str]) -> None:
        """Delete places that nothing else uses."""
        places = self.doc.data["places"]
        for name in names:
            places.pop(name, None)
        try:
            self._check_places()
        except HyPlanValueError as e:
            raise HyPlanValueError(f"Another place is defined from it: {e}.") from None
        users = [(f["name"], f["steps"]) for f in self.doc.flights]
        users += [(f"The version {v['name']!r} of {f['name']}", v["steps"])
                  for f in self.doc.flights for v in f["versions"]]
        users += [(f"The macro {key!r}", steps) for key, steps in self.doc.data["macros"].items()]
        for user, steps in users:
            for name in names:
                if rename_in_steps(steps, name, "\0") != steps:
                    raise HyPlanValueError(f"{user} uses {name}.")

    def _add_many(
        self, spots: list[LatLon], prefix: str, first: int, digits: int, kind: str,
    ) -> dict[str, Any]:
        added = []
        prefix = prefix or "P"  # a cleared field arrives as None
        for i, (lat, lon) in enumerate(spots):
            name = self._place_name(f"{prefix}{first + i:0{max(1, digits)}d}")
            place = {"latitude": round(lat, 6), "longitude": round(_wrap(lon), 6)}
            if kind:
                place["kind"] = kind  # type: ignore[assignment]
            self.doc.data["places"][name] = place
            added.append(f"p:{name}")
        return {"select": added}

    def places_on_line(
        self, start: str, end: str, prefix: str = "D", interval_nmi: float | None = None,
        count: int | None = None, offset_nmi: float = 0.0, first: int = 1, digits: int = 2,
        kind: str = "",
    ) -> dict[str, Any]:
        """Add places evenly along the line between two others."""
        a, b = self.find(start), self.find(end)
        bearing, meters = _inv(a, b)
        begin = float(offset_nmi or 0.0) * _NMI
        if interval_nmi:
            step = float(interval_nmi) * _NMI
            fits = math.floor((meters - begin) / step + 1e-9) + 1
            number = min(int(count), fits) if count else fits
        elif count:
            number = int(count)
            step = (meters - begin) / (number - 1) if number > 1 else 0.0
        else:
            raise HyPlanValueError("Give a distance between places or how many.")
        if not 0 < number <= 500:
            raise HyPlanValueError("That makes no places, or more than 500.")
        return self._add_many([_offset(a, begin + i * step, bearing) for i in range(number)],
                              prefix, int(first), int(digits), kind)

    def places_on_circle(
        self, center: str, radius_nmi: float, count: int, prefix: str = "C",
        first_bearing: float = 0.0, first: int = 1, digits: int = 2, kind: str = "",
    ) -> dict[str, Any]:
        """Add places evenly around a circle."""
        middle, number = self.find(center), int(count)
        if not 0 < number <= 500:
            raise HyPlanValueError("Give how many places, up to 500.")
        return self._add_many(
            [_offset(middle, float(radius_nmi) * _NMI, float(first_bearing) + 360.0 * i / number)
             for i in range(number)], prefix, int(first), int(digits), kind)

    def places_from_text(
        self, text: str, prefix: str = "P", first_at: str = "", kind: str = "",
    ) -> dict[str, Any]:
        """Add places from rows of text, optionally moved so the first is at *first_at*."""
        rows = read_positions(text)
        spots = [where for _, where, _ in rows]
        if first_at:
            to = self.find(first_at)
            spots = [_offset(to, _inv(spots[0], s)[1], _inv(spots[0], s)[0]) for s in spots]
        added = []
        for (name, _, rest), (lat, lon) in zip(rows, spots, strict=True):
            label = re.sub(r"[^\w-]+", "_", name).strip("_")
            if not label or label[0].isdigit():
                label = f"{prefix or 'P'}{label or 1}"
            label = self._free_name(label)
            place: dict[str, Any] = {"latitude": round(lat, 6), "longitude": round(_wrap(lon), 6)}
            if kind:
                place["kind"] = kind
            if any(rest):
                place["note"] = " ".join(c for c in rest if c)
            self.doc.data["places"][label] = place
            added.append(f"p:{label}")
        return {"select": added}

    def places_from_flight(self, flight: str, prefix: str = "K") -> dict[str, Any]:
        """Add a place wherever the flight changes direction or starts or ends a climb."""
        flown = self.doc.flown(flight)
        if flown.flight is None:
            raise HyPlanValueError(flown.problem)
        knots = flown.flight._knots
        lat, lon = knots[:, 1], knots[:, 2]
        course, _, length = _GEOD.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])
        keep = np.asarray(length) > 50.0  # very short pieces have no reliable direction
        spot = np.flatnonzero(keep)
        bend = np.abs((np.diff(np.asarray(course)[keep]) + 180.0) % 360.0 - 180.0) > 1.0
        slope = np.sign(np.round(np.diff(knots[:, 3])[keep], 0))
        spots: list[LatLon] = []
        for i in range(len(bend)):
            before, after = i > 0 and bend[i - 1], i + 1 < len(bend) and bend[i + 1]
            if (bend[i] and not (before and after)) or slope[i] != slope[i + 1]:
                at = float(lat[spot[i + 1]]), float(_wrap(lon[spot[i + 1]]))
                if not spots or _inv(spots[-1], at)[1] > 200.0:
                    spots.append(at)
        if not spots:
            raise HyPlanValueError("This flight has no changes of direction or altitude.")
        return self._add_many(spots, prefix, 1, 2, "")

    # -- macros and versions -------------------------------------------

    def save_macro(self, name: str, flight: str, steps: list[int] | None = None) -> None:
        """Keep steps under a name, to use again."""
        mine = self._steps(flight)
        chosen = self._chosen(flight, steps) if steps else range(len(mine))
        if not name.strip():
            raise HyPlanValueError("Give the macro a name.")
        self.doc.data["macros"][name.strip()] = copy.deepcopy(_unboxed([mine[i] for i in chosen]))

    def insert_macro(self, flight: str, name: str, at: int | None = None) -> dict[str, Any]:
        """Add a macro's steps to a flight."""
        if name not in self.doc.data["macros"]:
            raise HyPlanValueError(f"There is no macro {name!r}.")
        return self.add_steps(flight, _unboxed(self.doc.data["macros"][name]), at)

    def delete_macro(self, name: str) -> None:
        """Forget a macro.  Flights that used it keep their steps."""
        self.doc.data["macros"].pop(name, None)

    _KEPT = ("steps", "start", "finish", "takeoff_time", "aircraft", "wind", "notes", "sensor", "altitude_ft")

    def save_version(self, flight: str, name: str = "", notes: str = "") -> None:
        """Keep the flight as it is now, to return to."""
        data = self.doc.flight(flight)
        number = len(data["versions"]) + 1
        data["versions"].append({
            "id": new_id(), "name": name.strip() or f"Version {number}", "text": notes,
            "saved": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            **{k: copy.deepcopy(data[k]) for k in self._KEPT}})

    def restore_version(self, flight: str, version: str) -> None:
        """Go back to a kept version.  The flight as it was can be had by undo."""
        data = self.doc.flight(flight)
        kept = next(v for v in data["versions"] if v["id"] == version)
        # Versions kept by an older HyPlan do not have everything.
        data.update({k: copy.deepcopy(kept[k]) for k in self._KEPT if k in kept})
        boxes = {b["id"] for b in self.doc.data["boxes"]}
        data["steps"] = [s if s.get("box") in boxes else _unboxed([s])[0] for s in data["steps"]]

    def delete_version(self, flight: str, version: str) -> None:
        """Forget a kept version."""
        data = self.doc.flight(flight)
        data["versions"] = [v for v in data["versions"] if v["id"] != version]

    # -- flights -------------------------------------------------------

    def add_flight(
        self, name: str = "Flight", aircraft: str = "NASA_ER2", start: str = "",
        finish: str | None = None, takeoff_time: str = "", altitude_ft: Any = None,
        color: str | None = None,
    ) -> dict[str, Any]:
        """Add an empty flight.

        *start* is an airport code, or a position to start in the air.
        """
        script = FlightScript(name.strip() or "Flight")
        more = {"altitude_ft": float(altitude_ft)} if altitude_ft not in (None, "") else {}
        flight = self.doc.add_flight(script, aircraft, **more)
        values = {"start": start, "takeoff_time": takeoff_time,
                  "finish": start if finish is None else finish}
        if isinstance(self._endpoint(flight, start), dict):
            values["finish"] = finish or ""
        if color:
            values["color"] = color
        self.set_flight(flight["id"], values)
        return {"flight": flight["id"]}

    def _endpoint(self, flight: dict[str, Any], text: Any) -> Any:
        """An airport code, or a start in the air."""
        if not text or isinstance(text, dict):
            return text or None
        text = str(text).strip()
        if re.fullmatch(r"[A-Za-z0-9]{3,4}", text):
            try:
                return Airport(text.upper()).icao_code
            except HyPlanValueError:
                if text.upper() not in (n.upper() for n in self.doc.data["places"]):
                    raise
        lat, lon = self.find(text)
        before = flight["start"] if isinstance(flight["start"], dict) else {
            "heading": 0.0, "name": "Start", "altitude_ft": self._altitude(flight["id"])}
        return {**before, "latitude": lat, "longitude": lon}

    def set_flight(self, flight: str, values: dict[str, Any]) -> None:
        """Change a flight's settings."""
        data = self.doc.flight(flight)
        for key, value in values.items():
            if key == "name":
                value = str(value).strip()
                if not value:
                    raise HyPlanValueError("A flight needs a name.")
                if value.lower() in (f["name"].lower() for f in self.doc.flights if f is not data):
                    raise HyPlanValueError(f"There is already a flight named {value}.")
            elif key == "aircraft":
                self.doc.aircraft(value)
            elif key == "start":
                value = self._endpoint(data, value)
            elif key == "finish":
                value = Airport(str(value).strip().upper()).icao_code if value else None
            elif key == "takeoff_time":
                value = utc(datetime.datetime.fromisoformat(
                    value.replace("Z", "+00:00"))).isoformat() if value else None
            elif key == "altitude_ft":
                value = None if value in (None, "") else float(value)
            elif key == "wind":
                value = dict(value)
                if value.get("kind") == "constant":
                    value["speed_kt"] = float(value.get("speed_kt") or 0.0)
                    value["from_deg"] = float(value.get("from_deg") or 0.0) % 360.0
            elif key == "color":
                if not re.fullmatch(r"#[0-9a-fA-F]{6}", str(value)):
                    raise HyPlanValueError("Give a color as # and six digits, such as #1f6fd0.")
            elif key not in ("visible", "sensor", "notes", "version"):
                raise HyPlanValueError(f"A flight has no setting {key!r}.")
            data[key] = value

    def set_start(self, flight: str, values: dict[str, Any]) -> None:
        """Change altitude, heading or name of a start in the air."""
        start = self.doc.flight(flight)["start"]
        if not isinstance(start, dict):
            raise HyPlanValueError("This flight starts at an airport.")
        for key in ("altitude_ft", "heading"):
            if values.get(key) not in (None, ""):
                start[key] = float(values[key])
        if values.get("name"):
            start["name"] = str(values["name"])

    def remove_flight(self, flight: str) -> None:
        """Remove a flight and what was marked on it."""
        data = self.doc.flight(flight)
        self.doc.flights.remove(data)
        self.doc.data["boxes"] = [b for b in self.doc.data["boxes"] if b["flight"] != data["id"]]
        for note in self.doc.data["annotations"]:
            if note.get("flight") == data["id"]:
                note["flight"] = None

    def duplicate_flight(self, flight: str) -> dict[str, Any]:
        """Copy a flight."""
        data = copy.deepcopy(self.doc.flight(flight))
        data["id"], data["versions"] = new_id(), []
        for box in [b for b in self.doc.data["boxes"] if b["flight"] == flight]:
            copied = {**copy.deepcopy(box), "id": new_id(), "flight": data["id"]}
            self.doc.data["boxes"].append(copied)
            for step in data["steps"]:
                if step.get("box") == box["id"]:
                    step["box"] = copied["id"]
        data["name"] = unique(data["name"], (f["name"] for f in self.doc.flights))
        used = [f["color"] for f in self.doc.flights]
        data["color"] = next((c for c in COLORS if c not in used), data["color"])
        self.doc.flights.append(data)
        return {"flight": data["id"]}

    def order_flights(self, flights: list[str]) -> None:
        """Put the flights in this order."""
        self.doc.flights.sort(key=lambda f: flights.index(f["id"]) if f["id"] in flights else 999)

    def meet(
        self, flight: str, leader: str, at: str, lag_min: float = 0.0, within_nmi: float = 2.0,
    ) -> None:
        """Change a flight's takeoff so that it passes a place with another flight."""
        data = self.doc.flight(flight)
        when = self.doc.mission().meet(
            data["name"], self.doc.flight(leader)["name"], self.find(at),
            float(lag_min or 0.0) * ureg.minute, float(within_nmi) * ureg.nautical_mile)
        data["takeoff_time"] = when.replace(microsecond=0).isoformat()

    def arrive(self, flight: str, at: str, time: str, within_nmi: float = 2.0) -> None:
        """Change a flight's takeoff so that it first passes a place at a time."""
        data = self.doc.flight(flight)
        when = self.doc.mission().arrive_at(
            data["name"], self.find(at),
            utc(datetime.datetime.fromisoformat(time.replace("Z", "+00:00"))),
            float(within_nmi) * ureg.nautical_mile)
        data["takeoff_time"] = when.replace(microsecond=0).isoformat()

    # -- annotations ---------------------------------------------------

    def _annotation(self, key: str) -> dict[str, Any]:
        for note in self.doc.data["annotations"]:
            if note["id"] == key:
                return note  # type: ignore[no-any-return]
        raise HyPlanValueError("That mark is gone.")

    def add_annotation(
        self, kind: str, points: list[list[float]], name: str = "", note: str = "",
        flight: str | None = None,
    ) -> dict[str, Any]:
        """Mark a point, a dropsonde release or an area on the map."""
        prefix = {"point": "Mark", "dropsonde": "DS", "area": "Area"}.get(kind)
        if prefix is None:
            raise HyPlanValueError(f"There is no mark {kind!r}.")
        if kind == "area" and len(points) < 3:
            raise HyPlanValueError("An area needs at least three corners.")
        marks = self.doc.data["annotations"]
        number = 1 + sum(m["kind"] == kind for m in marks)
        auto = f"DS{number:02d}" if kind == "dropsonde" else f"{prefix} {number}"
        mark = {"id": new_id(), "kind": kind, "name": name or auto, "note": note,
                "flight": self.doc.flight(flight)["id"] if flight else None,
                "points": [[float(lat), float(lon)] for lat, lon in points]}
        marks.append(mark)
        refs = [f"a:{mark['id']}:{i}" for i in range(len(points))]
        if kind == "dropsonde" and flight and self.doc.flown(flight).flight is not None:
            self.snap(refs, None, flight)
        return {"select": refs, "annotation": mark["id"]}

    def set_annotation(self, annotation: str, values: dict[str, Any]) -> None:
        """Change a mark's name, note, kind or flight."""
        mark = self._annotation(annotation)
        mark.update({k: v for k, v in values.items() if k in ("name", "note", "kind", "flight")})

    def delete_annotation(self, annotation: str) -> None:
        """Remove a mark."""
        self.doc.data["annotations"].remove(self._annotation(annotation))

    # -- document ------------------------------------------------------

    def set_document(self, values: dict[str, Any]) -> None:
        """Change the mission's name or the units shown."""
        self.doc.data.update({k: v for k, v in values.items() if k in ("name", "units")})


def _optional(value: Any) -> float | None:
    """A number, or None for a blank."""
    return None if value is None or value == "" else float(value)


def nearest_on_tracks(where: LatLon, tracks: list[Any]) -> LatLon:
    """The nearest point to *where* on any of the tracks (rows of lat, lon)."""
    squeeze = math.cos(math.radians(where[0])) or 1e-6
    best, found = math.inf, where
    for track in tracks:
        east = (np.asarray(track)[:, 1] - where[1] + 180.0) % 360.0 - 180.0
        east = np.degrees(np.unwrap(np.radians(east))) * squeeze
        line = LineString(np.column_stack([east, np.asarray(track)[:, 0] - where[0]]))
        away = line.distance(Point(0, 0))
        if away < best:
            spot = line.interpolate(line.project(Point(0, 0)))
            best, found = away, (where[0] + spot.y, _wrap(where[1] + spot.x / squeeze))
    return found


def parse_position(text: str) -> LatLon | None:
    """A position from text such as ``36.5, -119.2`` or ``36 30 N 119 12 W``."""
    # Put a leading hemisphere letter, as in N36 30.0, after its number.
    if re.match(r"\s*[NSns]", text):
        text = re.sub(r"\b([NSEWnsew])\s*(\d[\d\s.:\u00b0'\"\u2032\u2033]*)", r"\2\1 ", text)
    text = text.strip()
    parts = [p for p in re.split(r"[,;\t]", text) if p.strip()]
    if len(parts) == 1:
        split = re.fullmatch(r"(.*?[NSns])[\s/]*([^NSns].*[EWew])", text) \
            or re.fullmatch(r"([NSns][^EWew]*?)[\s/]*([EWew].*)", text) \
            or re.fullmatch(r"([-+]?\d+(?:\.\d*)?)\s+([-+]?\d+(?:\.\d*)?)", text)
        parts = list(split.groups()) if split else []
    if len(parts) != 2 or re.search(r"[EWew]", parts[0]) or re.search(r"[NSns]", parts[1]):
        return None
    try:
        lat, lon = _degrees(parts[0].strip(), "latitude"), _degrees(parts[1].strip(), "longitude")
    except HyPlanValueError:
        return None
    return (lat, _wrap(lon)) if abs(lat) <= 90 and abs(lon) <= 360 else None


def read_positions(text: str) -> list[tuple[str, LatLon, list[str]]]:
    """Names, positions and the rest from rows of text.

    Each row has a latitude then a longitude, with a name before or after
    them, separated by commas, tabs, semicolons or spaces.  Cells with commas
    in them need quotes, or tabs between the cells.
    """
    found: list[tuple[str, LatLon, list[str]]] = []
    column = None  # where a heading row says the latitude is
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.split("#")[0].strip("\r\n ")
        if not line.strip():
            continue
        cells = _cells(line)
        filled = [i for i, c in enumerate(cells) if c]
        got = _find_position(
            [cells[i] for i in filled],
            None if column is None or column not in filled else filled.index(column))
        if got == "ambiguous":
            raise HyPlanValueError(
                f"Row {number} can be read in two ways: {line!r}. Put a heading row such as "
                "'name, latitude, longitude, altitude' above the rows, or a letter in the name.")
        if not isinstance(got, tuple):
            lat, lon = (next((i for i, c in enumerate(cells) if c.lower().startswith(k)), None)
                        for k in (("lat",), ("lon", "lng")))
            if not found and lat is not None and lon is not None:
                if lon < lat:
                    raise HyPlanValueError("Put the latitude before the longitude.")
                column = lat
            elif found or number > 3:  # a few heading rows at the top are fine
                raise HyPlanValueError(f"Row {number} has no latitude and longitude: {line!r}")
            continue
        first, used, where = got
        rest = cells[filled[first + used - 1] + 1:]
        name = " ".join(cells[i] for i in filled[:first])
        after = next((i for i, c in enumerate(rest) if c), None)
        if not first and after is not None and not _ALTITUDE.fullmatch(rest[after]):
            name = rest.pop(after)
        found.append((name, where, rest))
    if not found:
        raise HyPlanValueError("No positions were found.")
    return found


#: An altitude cell: a flight level, or a number with or without a unit.
_ALTITUDE = re.compile(r"(FL)?\s*([-+]?[\d.,]+)\s*(ft|feet|'|m)?", re.IGNORECASE)


def _cells(line: str) -> list[str]:
    """The cells of one row, some perhaps blank."""
    if re.search(r"[;\t]", line):
        return [c.strip().strip('"').strip() for c in re.split(r"[;\t]", line)]
    if "," in line:
        return [c.strip() for c in next(csv.reader([line], skipinitialspace=True))]
    # Degrees and minutes have spaces in them, so look for N, S, E and W first.
    words = line.split()
    for first in (0, 1):
        for last in range(len(words), first + 1, -1):
            part = " ".join(words[first:last])
            if re.search(r"[NSns]", part) and re.search(r"[EWew]", part) and parse_position(part):
                # In 1 36 30 N 119 12 W the 1 can be the point's number, or the degrees.
                north, east = re.split(r"[NSns]", part, maxsplit=1)
                if re.fullmatch(r"\d+", words[first]) and len(north.split()) > len(
                        re.findall(r"[\d.]+", east)) and parse_position(" ".join(words[first + 1:last])):
                    raise HyPlanValueError(
                        f"{line!r} can be read in two ways. Put commas between the name, "
                        "latitude and longitude.")
                return [*words[:first], part, *words[last:]]
    return [w.strip('"') for w in words]


def _find_position(
    cells: list[str], column: int | None,
) -> tuple[int, int, LatLon] | str | None:
    """Which cell a position starts at, how many cells it takes, and the position.

    *column* is where a heading row says it is.
    """
    def pair(first: int) -> LatLon | None:
        two = cells[first:first + 2]
        if len(two) < 2 or "," in "".join(two):
            return None
        return parse_position(", ".join(two))

    if column is not None and (where := pair(column)) is not None:
        return column, 2, where
    one, two = pair(0), pair(1)
    if one and two and re.fullmatch(r"\d+", cells[0]):
        # The first number can be a point's number or the latitude.
        if len(cells) < 4 or not _ALTITUDE.fullmatch(cells[3]):
            return "ambiguous"
        return 1, 2, two
    if one and two and re.fullmatch(r"[NSns]\d+", cells[0]):
        return 1, 2, two  # a name such as N1 or S2
    for first, where in enumerate((one, two)):
        if where is not None:
            return first, 2, where
    for first, cell in enumerate(cells[:2]):  # both in one cell
        where = None if re.fullmatch(r"[-+]?\d+,\d+", cell) else parse_position(cell)
        if where is not None:
            return first, 1, where
    return None


def _altitude_cell(point: str, rest: list[str]) -> float | None:
    """Feet from the cell after a position, or None if it is blank."""
    if not rest[0]:
        return None
    match = _ALTITUDE.fullmatch(rest[0])
    plain = match[2].replace(",", "") if match else ""
    if match is None or not re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)", plain) or (
            "," in match[2] and not re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d*)?", match[2])):
        raise HyPlanValueError(
            f"{point}: {rest[0]!r} is not an altitude. Give feet, such as 10000, or FL100.")
    if re.fullmatch(r"\d{1,3}", rest[0]) and len(rest) > 1 and re.fullmatch(
            r"\d{3}\s*(ft|feet|'|m)?", rest[1], re.IGNORECASE):
        raise HyPlanValueError(
            f"{point}: write the altitude {rest[0]},{rest[1]} without a comma, or in quotes.")
    unit = (match[3] or "").lower()
    return float(plain) * (100.0 if match[1] else 1.0 / _FT if unit == "m" else 1.0)


def _unboxed(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Steps as ordinary ones, which a flight box does not draw again."""
    return [{k: v for k, v in s.items() if k != "box"} for s in steps]
