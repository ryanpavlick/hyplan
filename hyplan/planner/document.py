"""The planner's document: flights, places, annotations and layers, with undo.

The document is plain JSON data.  Each flight holds the steps of a
:class:`~hyplan.script.FlightScript`; everything drawn or exported is worked
out from them, so the saved file never holds a computed result.
"""

from __future__ import annotations

import copy
import datetime
import json
import logging
import math
import re
import uuid
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .. import aircraft as _aircraft_module
from ..aircraft import Aircraft
from ..exceptions import HyPlanError, HyPlanValueError
from ..flight_line import FlightLine
from ..mission import Mission, MissionFlight
from ..pattern import Pattern
from ..planning import validate_flight_plan
from ..script import (
    STEP_KINDS,
    FlightScript,
    LatLon,
    ScriptRun,
    StepMark,
    _inv,
    _Values,
    place_from_dict,
    resolve_places,
)
from ..sun import sunpos
from ..units import ureg
from ..winds.utils import _resolve_wind_uv

if TYPE_CHECKING:
    import geopandas as gpd

logger = logging.getLogger(__name__)

FORMAT = "hyplan-planner"
#: One color per flight, in order; distinct with color-vision deficiencies.
COLORS = ("#1f6fd0", "#d9541e", "#0f8a5f", "#8a4fc7", "#b8860b", "#c2356b")
_MAX_UNDO = 200
_SUN_POINTS = 120


@lru_cache(maxsize=1)
def aircraft_names() -> dict[str, str]:
    """Aircraft classes HyPlan has, with the name to show for each."""
    names = {}
    for name in _aircraft_module.__all__:
        kind = getattr(_aircraft_module, name)
        if isinstance(kind, type) and issubclass(kind, Aircraft) and kind is not Aircraft:
            names[name] = name.replace("_", " ")
    return names


@lru_cache(maxsize=1)
def _aircraft_words() -> list[tuple[int, str, re.Pattern[str]]]:
    """Length, class and pattern of each way to write an aircraft."""
    out = []
    for name in aircraft_names():
        model = getattr(_aircraft_module, name)().aircraft_type
        for text in {name.split("_", 1)[-1], model}:
            letters = re.findall(r"[A-Za-z0-9]", text)
            # ER2, ER-2 and ER 2 are the same, but "September 2" is not an ER-2.
            after = r"(?!\d)" if letters[-1].isdigit() else r"(?![A-Za-z])"
            out.append((len(letters), name, re.compile(
                r"(?<![^\W_])" + r"[\s_()-]*".join(letters) + after, re.IGNORECASE)))
    return out


def match_aircraft(text: str) -> str | None:
    """The HyPlan aircraft that a file's wording names, or None."""
    found = [(size, name) for size, name, words in _aircraft_words() if words.search(text)]
    return max(found, key=lambda f: (f[0], f[1].startswith("NASA")))[1] if found else None


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def utc(time: datetime.datetime) -> datetime.datetime:
    if time.tzinfo is None:
        return time.replace(tzinfo=datetime.timezone.utc)
    return time.astimezone(datetime.timezone.utc)


def unique(name: str, taken: Iterable[str], sep: str = " ") -> str:
    """*name*, or *name 2*, *name 3*, ... if it is taken; *sep* goes before the number."""
    used = {t.lower() for t in taken}
    result, n = name, 2
    while result.lower() in used:
        result, n = f"{name}{sep}{n}", n + 1
    return result


@dataclass
class Flown:
    """What flying one flight of the document gave."""

    script: FlightScript
    aircraft: Aircraft | None = None
    run: ScriptRun | None = None
    flight: MissionFlight | None = None
    """None if nothing could be flown."""
    problem: str = ""
    problem_step: int | None = None
    notices: list[str] = field(default_factory=list)
    rev: int = 0
    wind_source: Any = None
    """Kept so that no other wind can get its ``id()``, which the cache goes by."""

    @property
    def plan(self) -> gpd.GeoDataFrame:
        if self.flight is None:
            raise HyPlanValueError(self.problem or f"{self.script.name} cannot be flown.")
        return self.flight.plan


class PlannerDocument:
    """Everything the planner edits.

    Args:
        data: A document saved earlier; by default a new, empty one.
        aircraft: Your own aircraft, by the name to show.
        winds: Wind fields, by the name to show.
    """

    def __init__(
        self,
        data: dict[str, Any] | None = None,
        *,
        aircraft: Mapping[str, Aircraft] | None = None,
        winds: Mapping[str, Any] | None = None,
    ):
        self.own_aircraft = dict(aircraft or {})
        self.winds = dict(winds or {})
        self.undo_stack: list[dict[str, Any]] = []
        self.redo_stack: list[dict[str, Any]] = []
        self._before: dict[str, Any] | None = None
        self._cache: dict[str, dict[str, Flown]] = {}
        self._good: dict[str, Flown] = {}
        self._aircraft: dict[str, Aircraft] = {}
        self._rev = 0
        self.changed = False
        """Whether there are edits since the last save."""
        self.data = self._complete(data or {})

    @staticmethod
    def _complete(data: dict[str, Any]) -> dict[str, Any]:
        """Fill in anything missing, such as from an older version.

        Raises:
            HyPlanValueError: If the data does not have the right shape.
        """
        full: dict[str, Any] = {
            "format": FORMAT, "format_version": 1, "name": "Untitled", "units": "aviation",
            "flights": [], "places": {}, "macros": {}, "annotations": [], "boxes": [], "layers": [],
            "view": {"projection": "EPSG:3857"}}
        full.update(copy.deepcopy(data))
        _need(isinstance(full["flights"], list) and all(
            isinstance(f, dict) for f in full["flights"]), "its flights")
        for flight in full["flights"]:
            for key, value in (
                ("id", new_id()), ("color", COLORS[0]), ("aircraft", "NASA_ER2"),
                ("wind", {"kind": "still"}), ("visible", True), ("altitude_ft", None),
                ("sensor", None), ("steps", []), ("versions", []), ("notes", ""),
                ("start", None), ("finish", None), ("takeoff_time", None), ("version", ""),
            ):
                flight.setdefault(key, value)
        _check_shape(full)
        return full

    # -- flights -------------------------------------------------------

    @property
    def flights(self) -> list[dict[str, Any]]:
        return self.data["flights"]  # type: ignore[no-any-return]

    def flight(self, ref: str) -> dict[str, Any]:
        """A flight by id or name."""
        for flight in self.flights:
            if ref in (flight["id"], flight["name"]):
                return flight
        raise HyPlanValueError(
            f"No flight named {ref!r}; have {', '.join(f['name'] for f in self.flights) or 'none'}.")

    def aircraft(self, name: str) -> Aircraft:
        """An aircraft by its name in the document."""
        if name in self.own_aircraft:
            return self.own_aircraft[name]
        if name not in self._aircraft:
            if name not in aircraft_names():
                raise HyPlanValueError(f"The aircraft {name!r} is not available here.")
            self._aircraft[name] = getattr(_aircraft_module, name)()
        return self._aircraft[name]

    def script(self, flight: dict[str, Any]) -> FlightScript:
        """A flight as a :class:`~hyplan.script.FlightScript`."""
        return FlightScript.from_dict({**flight, "places": self.data["places"]})

    def add_places(
        self, places: dict[str, dict[str, Any]], steps: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Add the places of a script, and return its steps with the names they got.

        A place whose name is taken by a different one is renamed, also in the
        script's other places.  Names differ by more than capitals, as they do
        in expressions.
        """
        mine = self.data["places"]
        taken = {n.upper(): n for n in mine}
        new = {name: dict(place) for name, place in places.items()}
        names: dict[str, str] = {}
        waiting = list(new)
        while waiting:
            # A rename changes formulas, after which those places may differ too.
            name = next((n for n in waiting if n.upper() in taken and new[n] != mine[
                n if n in mine else taken[n.upper()]]), None)
            if name is None:
                break
            waiting.remove(name)
            names[name] = other = unique(name, [*mine, *new, *names.values()], "_")
            # Two names that differ only in capitals are told apart by them.
            exact = sum(n.upper() == name.upper() for n in new) > 1
            steps = rename_in_steps(steps, name, other, exact)
            for place in new.values():
                if place.get("formula"):
                    place["formula"] = rename_in_steps(
                        [{"do": "fly_to", "to": f"={place['formula']}"}], name, other, exact,
                    )[0]["to"][1:]
        for name, place in new.items():
            if name in names or name.upper() not in taken:
                mine[names.get(name, name)] = place
        return steps

    def add_flight(self, script: FlightScript, aircraft: str, **more: Any) -> dict[str, Any]:
        """Add a script as a flight, sharing places with the others.

        A place whose name is taken by a different position is renamed.
        """
        content = script.to_dict()
        content["steps"] = self.add_places(content.pop("places"), content["steps"])
        used = [f["color"] for f in self.flights]
        color = next((c for c in COLORS if c not in used), COLORS[len(used) % len(COLORS)])
        content["name"] = unique(content["name"], (f["name"] for f in self.flights))
        flight = self._complete({"flights": [
            {**content, "aircraft": aircraft, "color": color, **more}]})["flights"][0]
        self.flights.append(flight)
        return flight  # type: ignore[no-any-return]

    # -- editing -------------------------------------------------------

    def edit(self, change: Callable[[], Any], done: bool = True) -> Any:
        """Apply a change that can be undone.

        Args:
            change: Modifies ``data``.  If it raises, nothing is changed, and
                an earlier part of the same drag stays.
            done: False while dragging; the whole drag is then one undo step.
        """
        before = copy.deepcopy(self.data)
        try:
            result = change()
        except Exception:
            self.data = before
            if done:
                self.finish()  # keep what was dragged so far as its own step
            raise
        if self._before is None:
            self._before = before
        if done:
            self.finish()
        return result

    def finish(self) -> None:
        """End a drag."""
        if self._before is not None and self._before != self.data:
            self.undo_stack.append(self._before)
            del self.undo_stack[:-_MAX_UNDO]
            self.redo_stack.clear()
            self.changed = True
        self._before = None

    def undo(self) -> None:
        self._swap(self.undo_stack, self.redo_stack)

    def redo(self) -> None:
        self._swap(self.redo_stack, self.undo_stack)

    def _swap(self, source: list[dict[str, Any]], other: list[dict[str, Any]]) -> None:
        self.finish()
        if source:
            other.append(self.data)
            view = self.data["view"]
            self.data = source.pop()
            self.data["view"] = view  # how the page is arranged is not undone
            self.changed = True

    # -- flying --------------------------------------------------------

    def _used_places(self, text: str) -> dict[str, Any]:
        """Places a flight may use, so that moving others does not replan it."""
        places = self.data["places"]
        used: dict[str, Any] = {}
        queue = [text]
        while queue:
            text = queue.pop()
            for name, place in places.items():
                if name not in used and re.search(
                        rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE):
                    used[name] = place
                    queue.append(place.get("formula", ""))
        return used

    def flown(self, ref: str) -> Flown:
        """The flight as planned now; only replanned if something it uses changed."""
        flight = self.flight(ref)
        keys = ("name", "aircraft", "wind", "steps", "start", "finish", "takeoff_time")
        # Names are looked up in this text, so letters such as é must stay as they are.
        content = json.dumps([flight[k] for k in keys], ensure_ascii=False)
        content += json.dumps(self._used_places(content), ensure_ascii=False)
        wind, source = flight["wind"], None
        if wind.get("kind") == "source":
            source = self.winds.get(wind.get("source"))
            content += str(id(source))
        known = self._cache.setdefault(flight["id"], {})
        if content not in known:
            self._rev += 1
            known[content] = self._fly(flight)
            known[content].rev = self._rev
            known[content].wind_source = source
            while len(known) > 20:
                known.pop(next(iter(known)))
        result = known[content]
        if not result.problem:
            self._good[flight["id"]] = result
        return result

    def last_good(self, ref: str) -> Flown | None:
        """The last version of a flight that could be flown."""
        return self._good.get(self.flight(ref)["id"])

    def _fly(self, flight: dict[str, Any]) -> Flown:
        script = FlightScript(flight["name"])
        flown = Flown(script)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                flown.script = script = self.script(flight)
                if script.takeoff_time is None:
                    raise HyPlanValueError("Set the takeoff time.")
                script.takeoff_time = utc(script.takeoff_time)
                flown.aircraft = self.aircraft(flight["aircraft"])
                wind = self.wind(flight, flown.notices)
                run = flown.run = script.fly(flown.aircraft, partial=True, **wind)
                flown.problem, flown.problem_step = run.problem, run.problem_step
                if not run.problem or run._plan is not None or (
                        run.builder is not None and run.builder._items):
                    flown.flight = MissionFlight(
                        flight["name"], run.plan(), script.takeoff_time, flown.aircraft)
                flown.notices += run.messages
            except (HyPlanError, KeyError, TypeError, ValueError, AttributeError, RecursionError,
                    ArithmeticError, IndexError) as e:
                flown.problem = flown.problem or (
                    str(e) if isinstance(e, HyPlanError) else f"{type(e).__name__}: {e}")
        flown.problem = flown.problem.removeprefix(f"{script.name} ")
        notices = [str(w.message) for w in caught if issubclass(w.category, UserWarning)
                   and "Verify this is intended" not in str(w.message)]
        flown.notices = list(dict.fromkeys([*flown.notices, *notices]))
        return flown

    def wind(self, flight: dict[str, Any], notices: list[str] | None = None) -> dict[str, Any]:
        """Wind settings for ``compute_flight_plan``."""
        wind = flight["wind"]
        if wind.get("kind") == "constant":
            return {"wind_speed": float(wind.get("speed_kt") or 0.0) * ureg.knot,
                    "wind_direction": float(wind.get("from_deg") or 0.0)}
        if wind.get("kind") == "source":
            source = self.winds.get(wind.get("source"))
            if source is not None:
                return {"wind_source": source}
            if notices is not None:
                notices.append(
                    f"The wind {wind.get('source')!r} is not loaded, so this is planned in still air.")
        return {}

    def mission(self) -> Mission:
        """All flights that can be flown, as a :class:`~hyplan.mission.Mission`.

        Raises:
            HyPlanValueError: If a flight cannot be flown as it is now.
        """
        mission = Mission(self.data["name"])
        for flight in self.flights:
            flown = self.flown(flight["id"])
            if flown.problem or flown.flight is None:
                raise HyPlanValueError(f"{flight['name']}: {flown.problem or 'nothing to fly'}")
            mission._store(flown.flight)
        return mission

    def positions(self) -> dict[str, LatLon]:
        """Positions of all places that can be worked out."""
        places = {n: place_from_dict(p) for n, p in self.data["places"].items()}
        try:
            return resolve_places(places)
        except HyPlanValueError:
            found = {}
            for name in places:
                try:
                    used = self._used_places(name)
                    found[name] = resolve_places(
                        {n: place_from_dict(p) for n, p in used.items()})[name]
                except (HyPlanValueError, KeyError):
                    continue
            return found

    # -- what the browser draws ----------------------------------------

    def describe_flight(self, ref: str, sun: bool = True) -> dict[str, Any]:
        """A flight's track, rows and totals, in feet, nmi, knots and minutes."""
        flight = self.flight(ref)
        flown = self.flown(ref)
        shown = flown if flown.flight is not None else self.last_good(ref)
        out: dict[str, Any] = {
            "id": flight["id"], "problem": flown.problem, "problem_step": flown.problem_step,
            "notices": flown.notices, "stale": shown is not flown, "track": None,
            "rows": [], "marks": [], "handles": self.handles(flight)}
        mark_of: dict[int, StepMark] = {}
        if flown.run is not None:
            for mark in flown.run.marks:
                mark_of.setdefault(mark.step, mark)
            out["marks"] = [
                [m.step, round(m.start_min, 3), round(m.end_min, 3)] for m in flown.run.marks]
        out["rows"] = rows = self._rows(flight, flown, mark_of)
        if shown is None or shown.flight is None:
            return out
        knots, plan = shown.flight._knots, shown.flight.plan
        ends = plan["time_to_segment"].cumsum().to_numpy(dtype=float)
        starts = ends - plan["time_to_segment"].to_numpy(dtype=float)
        on_line = (plan["segment_type"] == "flight_line").to_numpy()
        aircraft = shown.aircraft
        assert aircraft is not None
        out["track"] = {
            "min": np.round(knots[:, 0] / 60.0, 4).tolist(),
            "lat": np.round(knots[:, 1], 5).tolist(),
            "lon": np.round(knots[:, 2], 5).tolist(),
            "ft": np.round(knots[:, 3]).tolist(),
            "lines": [[round(a, 4), round(b, 4)] for a, b in zip(
                starts[on_line], ends[on_line], strict=True)]}
        out["takeoff_ms"] = shown.flight.takeoff_time.timestamp() * 1000
        out["total_min"] = float(knots[-1, 0]) / 60.0
        out["total_nmi"] = float(plan["distance"].sum())
        out["endurance_min"] = (
            None if aircraft.endurance is None else aircraft.endurance.m_as(ureg.minute))
        out["ceiling_ft"] = aircraft.service_ceiling.m_as(ureg.foot)
        if shown is flown:
            self._add_leg_values(rows, flight, flown, starts, ends)
        if sun:
            out["sun"] = self._sun(shown.flight, rows if shown is flown else [])
        return out

    @staticmethod
    def _sun(flight: MissionFlight, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Sun elevation and azimuth along the track, and on each row."""
        end = float(flight._knots[-1, 0])
        timed = [r for r in rows if r.get("min") is not None]
        even = np.linspace(0.0, end, _SUN_POINTS)
        seconds = np.concatenate([even, [r["min"] * 60.0 for r in timed]])
        where = flight._at(seconds)
        times = pd.DatetimeIndex(
            pd.Timestamp(flight.takeoff_time) + pd.to_timedelta(seconds, unit="s"))
        azimuth, zenith = sunpos(times, where[:, 0], where[:, 1])[:2]
        elevation = 90.0 - np.asarray(zenith, dtype=float)
        azimuth = np.asarray(azimuth, dtype=float)
        for row, up, along in zip(
                timed, elevation[_SUN_POINTS:], azimuth[_SUN_POINTS:], strict=True):
            row["sun_elevation"], row["sun_azimuth"] = round(float(up), 2), round(float(along), 1)
        return {
            "min": np.round(even / 60.0, 3).tolist(),
            "elevation": np.round(elevation[:_SUN_POINTS], 2).tolist(),
            "azimuth": np.round(azimuth[:_SUN_POINTS], 1).tolist()}

    def _add_leg_values(
        self, rows: list[dict[str, Any]], flight: dict[str, Any], flown: Flown,
        starts: Any, ends: Any,
    ) -> None:
        """Distance, course, speed and headwind of the leg that arrives at each row."""
        assert flown.flight is not None
        plan = flown.flight.plan
        length = plan["distance"].to_numpy(dtype=float)
        nodes = np.concatenate([[0.0], ends])
        gone = np.concatenate([[0.0], np.cumsum(length)])
        before = 0.0
        for row in rows:
            at = row.get("min")
            if at is None:
                continue
            total = float(np.interp(at, nodes, gone))
            row["total_nmi"], row["leg_nmi"] = round(total, 2), round(total - before, 2)
            row["leg_min"] = round(at - max((r["min"] for r in rows[:rows.index(row)]
                                             if r.get("min") is not None), default=0.0), 2)
            before = total
            k = max(0, min(int(np.searchsorted(ends, at - 1e-3)), len(plan) - 1))
            seg = plan.iloc[k]
            if seg["segment_type"] == "loiter" and k:
                k -= 1
                seg = plan.iloc[k]
            middle = (starts[k] + ends[k]) / 2
            course = float(seg["end_heading"]) % 360.0
            if row["step"] is None or not _turns(flight["steps"][row["step"]]):
                middle, course = _main_course(flown.flight, starts[k], ends[k]) or (middle, course)
            row["course"] = round(course, 1) % 360.0
            minutes = ends[k] - starts[k]
            row["ground_kt"] = round(length[k] / minutes * 60.0, 1) if minutes > 0 else None
            row["headwind_kt"] = self._headwind(flight, flown, course, middle)

    def _headwind(
        self, flight: dict[str, Any], flown: Flown, course: float, minute: float,
    ) -> float | None:
        wind = self.wind(flight)
        if not wind or flown.flight is None:
            return None
        lat, lon, feet = flown.flight._at(minute * 60.0)[0]
        when = flown.flight.takeoff_time + datetime.timedelta(minutes=minute)
        try:
            uv = _resolve_wind_uv(
                lat, lon, feet * ureg.foot, when, wind.get("wind_source"),
                wind.get("wind_speed"), wind.get("wind_direction"))
        except HyPlanError:
            return None
        if uv is None:
            return 0.0
        angle = math.radians(course)
        along = uv[0] * math.sin(angle) + uv[1] * math.cos(angle)
        return round(-float((along * ureg.meter / ureg.second).m_as(ureg.knot)), 1)

    # -- rows and handles ----------------------------------------------

    def handles(self, flight: dict[str, Any]) -> list[dict[str, Any]]:
        """Points of a flight that can be dragged on the map.

        References are ``"s:<step>:<setting>"`` for a position in a step,
        ``"p:<name>"`` for a place, and ``"start"``.
        """
        out = []
        start = flight["start"]
        if isinstance(start, dict):
            out.append({"ref": "start", "name": start.get("name") or "Start",
                        "lat": start["latitude"], "lon": start["longitude"], "kind": "point"})
        for i, step in enumerate(flight["steps"]):
            do = step.get("do")
            if do not in STEP_KINDS:
                continue
            if do == "pattern":
                lat, lon = Pattern.from_dict(step["pattern"])._current_centre()
                out.append({"ref": f"s:{i}:pattern", "lat": lat, "lon": lon, "kind": "center",
                            "name": step["pattern"].get("name") or "Pattern"})
                continue
            for setting in STEP_KINDS[do].settings:
                where = literal(step.get(setting.key)) if setting.kind == "place" else None
                if where is not None:
                    out.append({
                        "ref": f"s:{i}:{setting.key}", "lat": where[0], "lon": where[1],
                        "name": point_name(flight, i, setting.key),
                        "kind": "center" if setting.key == "around" else "point"})
        return out

    def _rows(
        self, flight: dict[str, Any], flown: Flown, marks: dict[int, StepMark],
    ) -> list[dict[str, Any]]:
        """One row per point of the flight, in the order flown.

        ``edit`` lists what can be changed in the table.
        """
        rows: list[dict[str, Any]] = []
        times: dict[int, int] = {}
        for done in flown.run.marks if flown.run else []:
            times[done.step] = times.get(done.step, 0) + 1

        def add(step: int | None, ref: str | None, **values: Any) -> None:
            rows.append({"step": step, "ref": ref, **values})

        start = flight["start"]
        if isinstance(start, dict):
            add(None, "start", name=start.get("name") or "Start", lat=start["latitude"],
                lon=start["longitude"], alt_ft=start.get("altitude_ft"), min=0.0,
                edit=["lat", "lon", "alt_ft"])
        elif start and flown.script.start is not None:
            field_ = flown.script.start
            add(None, None, name=start, lat=field_.latitude, lon=field_.longitude,
                alt_ft=_feet(field_), min=0.0, edit=[])
        for i, step in enumerate(flight["steps"]):
            kind = STEP_KINDS.get(str(step.get("do")))
            if kind is None:
                continue
            mark = marks.get(i)
            common = {
                "comment": step.get("comment", ""), "times": times.get(i, 0),
                "kt": step.get("speed_kt"), "hold": step.get("hold_min")}
            keys = [s.key for s in kind.settings]
            able = [k for k, key in (
                ("kt", "speed_kt"), ("hold", "hold_min"), ("alt_ft", "altitude_ft")) if key in keys]
            if kind.do == "line":
                for end, at in zip(("from", "to"), _passed(flown, mark, "flight_line"), strict=True):
                    self._point_row(add, flight, flown, i, end, mark, at, step.get("altitude_ft"), able, common)
            elif kind.do == "waypoint":
                arrive, _ = _passed(flown, mark, "loiter")
                self._point_row(
                    add, flight, flown, i, "at", mark, arrive, step.get("altitude_ft"), able,
                    common)
            elif kind.do == "pattern":
                lat, lon = Pattern.from_dict(step["pattern"])._current_centre()
                add(i, f"s:{i}:pattern", name=step["pattern"].get("name") or "Pattern",
                    lat=lat, lon=lon, alt_ft=None if mark is None else mark.altitude_ft,
                    min=None if mark is None else mark.end_min, edit=["lat", "lon"], **common)
            elif mark is not None and (mark.end_min > mark.start_min or "to" in keys):
                key = next((k for k in ("to", "at") if k in keys), None)
                ends_there = key is not None and kind.do in ("fly_to", "dive", "land", "crenellate")
                where = literal(step.get(key)) if ends_there and key else None
                add(i, f"s:{i}:{key}" if where else None,
                    name=point_name(flight, i, key or ""),
                    lat=where[0] if where else mark.latitude,
                    lon=where[1] if where else mark.longitude,
                    alt_ft=mark.altitude_ft, min=mark.end_min,
                    edit=[*(["lat", "lon"] if where else []), *able], **common)
        finish = flown.script.finish
        if finish is not None and not any(
                s.get("do") == "land" for s in flight["steps"]) and flight["steps"]:
            landed = None
            if flown.flight is not None and not flown.problem:
                landed = float(flown.flight._knots[-1, 0]) / 60.0
            add(None, None, name=flight["finish"], lat=finish.latitude, lon=finish.longitude,
                alt_ft=_feet(finish), min=landed, edit=[])
        return rows

    def _point_row(
        self, add: Callable[..., None], flight: dict[str, Any], flown: Flown, i: int, key: str,
        mark: StepMark | None, at: float | None, feet: Any, able: list[str], common: dict[str, Any],
    ) -> None:
        value = flight["steps"][i].get(key)
        where = literal(value)
        ref = f"s:{i}:{key}"
        can = ["lat", "lon", *able]
        if where is None:
            name = str(value or "").strip()
            # Steps before this one can give a name another position.
            moved = mark is not None and _redefined(flight["steps"][:i], value)
            place = None if moved else next(
                (n for n in self.data["places"] if n.upper() == name.upper()), None)
            where = self.positions().get(place) if place else \
                self._worked_out(flown, flight["steps"][i], key, mark, moved)
            ref = f"p:{place}" if place else ""
            if place is None or self.data["places"][place].get("formula"):
                can = list(able)
        add(i, ref or None, name=point_name(flight, i, key),
            lat=where[0] if where else None, lon=where[1] if where else None,
            alt_ft=feet, min=at, edit=can, **common)

    def _worked_out(
        self, flown: Flown, step: dict[str, Any], key: str, mark: StepMark | None, moved: bool,
    ) -> LatLon | None:
        """A position given as an airport, text or an expression.

        *moved* if it uses a name that the flight itself changes.
        """
        if not moved:
            values = _Values({})
            values.positions, values.step = self.positions(), step
            try:
                return values.place(key)
            except (HyPlanValueError, KeyError, TypeError):
                pass  # it depends on the flight, so see where that went
        if mark is None or flown.run is None:
            return None
        end = mark.latitude, mark.longitude
        if key == "at":
            return end
        lines = [x for x in flown.run.sequence if isinstance(x, FlightLine)]
        line = min(lines, key=lambda x: _inv((x.lat2, x.lon2), end)[1], default=None)
        if line is None:
            return None
        return (line.lat1, line.lon1) if key == "from" else (line.lat2, line.lon2)

    # -- checks --------------------------------------------------------

    def checks(self) -> list[dict[str, str]]:
        """Problems and limits, most serious first."""
        out: list[dict[str, str]] = []
        mission = Mission()
        for flight in self.flights:
            flown = self.flown(flight["id"])
            if flown.problem:
                out.append({"level": "error", "flight": flight["id"],
                            "text": f"{flight['name']}: {flown.problem}"})
                continue
            if flown.flight is None or flown.aircraft is None:
                continue
            out += [{"level": "warning", "flight": flight["id"],
                     "text": f"{flight['name']}: {issue.message}"}
                    for issue in validate_flight_plan(flown.plan, flown.aircraft)]
            out += [{"level": "info", "flight": flight["id"],
                     "text": f"{flight['name']}: {notice}"} for notice in flown.notices]
            mission._store(flown.flight)
        for near in mission.close_approaches():
            out.append({"level": "warning", "flight": self.flight(near.flights[0])["id"], "text": (
                f"{near.flights[0]} and {near.flights[1]} come within "
                f"{near.horizontal.m_as('nautical_mile'):.1f} nmi and "
                f"{near.vertical.m_as('foot'):,.0f} ft at {near.time:%H:%M} UTC.")})
        order = {"error": 0, "warning": 1, "info": 2}
        return sorted(out, key=lambda c: order[c["level"]])

    # -- files ---------------------------------------------------------

    def save(self, filepath: str | Path) -> None:
        """Write a HyPlan planner file."""
        self.finish()
        Path(filepath).write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        self.changed = False


def _feet(airport: Any) -> float:
    return 0.0 if airport.elevation is None else float(airport.elevation.m_as(ureg.foot))


def _need(ok: bool, what: str) -> None:
    if not ok:
        raise HyPlanValueError(f"This file is damaged: {what} cannot be read.")


def check_steps(steps: Any, what: str) -> None:
    """Refuse steps that could not even be shown."""
    _need(isinstance(steps, list), f"the steps of {what}")
    for i, step in enumerate(steps, start=1):
        _need(isinstance(step, dict) and isinstance(step.get("do"), str), f"step {i} of {what}")
        if step["do"] == "pattern":
            try:
                Pattern.from_dict(step["pattern"])._current_centre()
            except (HyPlanError, KeyError, TypeError, ValueError, AttributeError):
                _need(False, f"the pattern in step {i} of {what}")


def check_places(places: Any) -> None:
    """Refuse places without a position or formula."""
    _need(isinstance(places, dict), "its places")
    for name, place in places.items():
        _need(isinstance(place, dict) and isinstance(place.get("formula", ""), str) and bool(
            place.get("formula") or _numbers(place.get("latitude"), place.get("longitude"))),
            f"the place {name}")


def _numbers(*values: Any) -> bool:
    return all(isinstance(v, (int, float)) for v in values)


def _check_shape(data: dict[str, Any]) -> None:
    """Refuse a document that the planner could not show or edit."""
    for key in ("annotations", "boxes", "layers"):
        _need(isinstance(data[key], list) and all(
            isinstance(x, dict) and isinstance(x.get("id"), str)
            and isinstance(x.get("name"), str) for x in data[key]), f"its {key}")
    _need(isinstance(data["name"], str), "its name")
    _need(isinstance(data["view"], dict), "its view")
    check_places(data["places"])
    _need(isinstance(data["macros"], dict), "its macros")
    for name, steps in data["macros"].items():
        check_steps(steps, f"the macro {name}")
    for flight in data["flights"]:
        name = flight.get("name")
        _need(isinstance(name, str), "the name of a flight")
        for key in ("id", "aircraft", "color"):
            _need(isinstance(flight[key], str), f"the {key} of {name}")
        for key in ("finish", "takeoff_time"):
            _need(flight[key] is None or isinstance(flight[key], str), f"the {key} of {name}")
        start, wind, versions = flight["start"], flight["wind"], flight["versions"]
        _need(start is None or isinstance(start, str) or (isinstance(start, dict) and _numbers(
            start.get("latitude"), start.get("longitude"))), f"the start of {name}")
        _need(isinstance(wind, dict) and isinstance(wind.get("source", ""), (str, type(None))),
              f"the wind of {name}")
        check_steps(flight["steps"], name)
        _need(isinstance(versions, list), f"the versions of {name}")
        for old in versions:
            _need(isinstance(old, dict) and isinstance(old.get("id"), str), f"a version of {name}")
            check_steps(old.get("steps", []), f"a version of {name}")
    _need(len({f["id"] for f in data["flights"]}) == len(data["flights"]),
          "a flight with the id of another")
    for layer in data["layers"]:
        _need(isinstance(layer.get("settings"), dict) and isinstance(layer.get("kind"), str),
              f"the layer {layer['name']}")
    for what, key in (("annotations", "points"), ("boxes", "area")):
        for shape in data[what]:
            points = shape.get(key)
            _need(isinstance(points, list) and bool(points)
                  and all(literal(p) is not None for p in points), f"{shape['name']}")
    for mark in data["annotations"]:
        _need(mark.get("kind") in ("point", "dropsonde", "area"), mark["name"])


def _main_course(flight: MissionFlight, start: float, end: float) -> tuple[float, float] | None:
    """The course that most of a leg is flown on, and a minute when it is.

    The end of a leg will not do, because it can have the turn onto the next one.
    """
    minutes = np.linspace(start, end, 26)
    where = flight._at(minutes * 60.0)
    pieces = [_inv((a[0], a[1]), (b[0], b[1])) for a, b in pairwise(where)]
    if sum(meters for _, meters in pieces) < 10.0:
        return None
    courses = np.array([course for course, _ in pieces])
    off = np.abs((courses[:, None] - courses + 180.0) % 360.0 - 180.0)
    alike = (off < 5.0).sum(axis=1)
    best = np.flatnonzero(alike == alike.max())
    i = int(best[len(best) // 2])
    return float(minutes[i] + minutes[i + 1]) / 2, float(courses[i])


def _passed(
    flown: Flown, mark: StepMark | None, segment: str,
) -> tuple[float | None, float | None]:
    """Minutes at which a waypoint or line begins and ends, without the way there.

    *segment* is what the plan calls it: a line, or a waypoint's hold.
    """
    if mark is None:
        return None, None
    begin, end = mark.start_min, mark.end_min
    if flown.flight is None or flown.run is None or flown.run.builder is None:
        return begin, end
    # In a flight with maneuvers the mark has the whole step, so look in the plan.
    plan = flown.flight.plan
    ends = plan["time_to_segment"].cumsum().to_numpy(dtype=float)
    starts = ends - plan["time_to_segment"].to_numpy(dtype=float)
    hits = np.flatnonzero(
        (plan["segment_type"] == segment).to_numpy() & (starts < end - 0.05) & (ends > begin + 0.05))
    if segment == "loiter":
        return (max(begin, float(starts[hits[-1]])) if len(hits) else end), end
    return (float(starts[hits[0]]), float(ends[hits[-1]])) if len(hits) else (begin, end)


def _redefined(steps: list[dict[str, Any]], value: Any) -> bool:
    """Whether a position uses a name that one of these steps sets."""
    names = {str(s.get("place" if s.get("do") == "set_place" else "variable") or "").strip()
             for s in steps if s.get("do") in ("set", "set_place", "for")}
    text = json.dumps(value, ensure_ascii=False)
    return any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text, re.IGNORECASE)
               for n in names if n)


def _turns(step: dict[str, Any]) -> bool:
    """Whether a step ends in another direction than it is flown in."""
    kind = STEP_KINDS.get(str(step.get("do")))
    return kind is not None and (
        kind.group in ("Turns", "Time on station") or kind.do == "spiral")


def literal(value: Any) -> LatLon | None:
    """The position, if a setting holds one as two numbers."""
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(
            isinstance(v, (int, float)) for v in value):
        return float(value[0]), float(value[1])
    return None


def point_name(flight: dict[str, Any], i: int, key: str) -> str:
    """What to call a point of a step."""
    step = flight["steps"][i]
    do = step.get("do")
    name = step.get("name")
    if do == "line":
        end = "start" if key == "from" else "end"
        if name:
            return f"{name} {end}"
        value = step.get(key)
        if isinstance(value, str) and re.fullmatch(r"[\w .-]+", value):
            return value
        number = sum(s.get("do") == "line" for s in flight["steps"][:i + 1])
        return f"Line {number} {end}"
    if name:
        return str(name)
    value = step.get(key)
    if isinstance(value, str) and re.fullmatch(r"[\w .-]+", value.strip()):
        return value.strip()
    if do == "waypoint":
        return f"Point {sum(s.get('do') == 'waypoint' for s in flight['steps'][:i + 1])}"
    return STEP_KINDS[str(do)].label


def rename_in_steps(
    steps: list[dict[str, Any]], old: str, new: str, exact: bool = False,
) -> list[dict[str, Any]]:
    """Steps with a place's new name wherever they mention the old one.

    Capitals do not matter, unless *exact*.
    """
    word = re.compile(
        rf"(?<![\w$]){re.escape(old)}(?!\w)", 0 if exact else re.IGNORECASE)

    def same(text: str) -> bool:
        return text.strip() == old if exact else text.strip().upper() == old.upper()

    def fix(value: Any, kind: str) -> Any:
        if isinstance(value, list):
            return [fix(v, kind) for v in value]
        if not isinstance(value, str) or kind in ("text", "choice"):
            return value
        return new if same(value) else word.sub(new, value) if re.search(r"[=($<>]", value) else value

    out = []
    for step in steps:
        kinds = {s.key: s.kind for s in STEP_KINDS[step["do"]].settings} \
            if step.get("do") in STEP_KINDS else {}
        out.append({k: fix(v, kinds.get(k, "text")) for k, v in step.items()})
        if step.get("do") == "set_place" and same(str(step.get("place", ""))):
            out[-1]["place"] = new
    return out


def distance_nmi(a: LatLon, b: LatLon) -> float:
    return _inv(a, b)[1] / 1852.0
