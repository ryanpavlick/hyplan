"""Planner edits for HyPlan's own survey tools.

Flight boxes, route optimization, changes to flight lines, two-aircraft
lines and satellite underflights.  A flight box stays in the document: its
lines are drawn again whenever its area or settings change.
"""

from __future__ import annotations

import datetime
import math
import re
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.ops import unary_union

from ..exceptions import HyPlanError, HyPlanValueError
from ..flight_box import box_around_polygon, box_around_polygon_terrain
from ..flight_line import FlightLine
from ..flight_optimizer import greedy_optimize, optimize_route
from ..flight_patterns import coordinated_line
from ..geometry import minimum_rotated_rectangle, rectangle_dimensions
from ..glint import compute_glint_vectorized, fraction_exceeding_glint_threshold
from ..instruments import create_sensor
from ..instruments.dropsondes import releases_along_flight_line
from ..script import (
    _BLOCKS,
    FlightScript,
    LatLon,
    _inv,
    _object,
    _offset,
    _Runner,
    _set_headings,
    _Values,
    _wrap,
    step_from_object,
)
from ..sun import sunpos
from ..swath import generate_swath_polygon
from ..units import ureg
from ..waypoint import Waypoint
from .document import COLORS, PlannerDocument, new_id, unique, utc

if TYPE_CHECKING:
    from ..aircraft import Aircraft

_NMI = 1852.0
_GLINT_DEG = 25.0
_SAME_PASS = datetime.timedelta(minutes=20)
_BOX_KEYS = (
    "name", "area", "sensor", "spacing_nmi", "overlap", "heading", "altitude_ft", "pixel_m",
    "agl_ft", "terrain", "alternate", "clip", "first")
#: What a new flight box has unless told otherwise.  ``heading`` is degrees,
#: ``long`` (along the area's long side) or ``sun`` (toward or away from it).
BOX_DEFAULTS: dict[str, Any] = {
    "sensor": None, "spacing_nmi": None, "overlap": 20.0, "heading": "long",
    "altitude_ft": None, "pixel_m": None, "agl_ft": None, "terrain": False,
    "alternate": True, "clip": True, "first": 1}
#: Steps that change what the settings of later steps mean.
_SETTERS = ("set", "set_place", "defaults")


class SurveyEdits:
    """Part of :class:`~hyplan.planner.edits.Edits`."""

    doc: PlannerDocument

    if TYPE_CHECKING:
        def _steps(self, flight: str) -> list[dict[str, Any]]: ...
        def _altitude(self, flight: str, altitude_ft: Any = None) -> Any: ...
        def _step_refs(self, steps: list[dict[str, Any]], first: int) -> list[str]: ...
        def add_steps(
            self, flight: str, steps: list[dict[str, Any]], at: int | None = None,
        ) -> dict[str, Any]: ...
        def find(self, text: str) -> LatLon: ...
        def meet(self, flight: str, leader: str, at: str, lag_min: float = 0.0,
                 within_nmi: float = 2.0) -> None: ...

    # -- flight boxes --------------------------------------------------

    def box(self, box: str) -> dict[str, Any]:
        """A flight box by id."""
        for found in self.doc.data["boxes"]:
            if found["id"] == box:
                return found  # type: ignore[no-any-return]
        raise HyPlanValueError("That flight box is gone.")

    def add_box(
        self, flight: str, area: list[list[float]] | None = None, at: int | None = None,
        center: str | list[float] | None = None, length_nmi: float | None = None,
        width_nmi: float | None = None, **settings: Any,
    ) -> dict[str, Any]:
        """Cover an area with parallel flight lines.

        Args:
            flight: Flight to add the lines to.
            area: Corners as latitude and longitude; or give *center*,
                *length_nmi* and *width_nmi* for a rectangle.
            at: Step to put the lines before.
            center: Middle of the rectangle: a position or a place.
            length_nmi: Length of the rectangle along its heading.
            width_nmi: Its width.
            **settings: See :data:`BOX_DEFAULTS`.  Lines are spaced by the
                *sensor*'s swath and the *overlap* (percent), or by
                *spacing_nmi*.
        """
        unknown = set(settings) - set(_BOX_KEYS)
        if unknown:
            raise HyPlanValueError(f"A flight box has no setting {', '.join(sorted(unknown))}.")
        box = {**BOX_DEFAULTS, **{k: v for k, v in settings.items() if v not in (None, "")}}
        if area is None:
            if center is None or not length_nmi or not width_nmi:
                raise HyPlanValueError("Give the area's corners, or its center, length and width.")
            where = self.find(center) if isinstance(center, str) else (center[0], center[1])
            # "sun" and "long" are about the lines; the rectangle then points north.
            turned = 0.0
            if _is_number(box["heading"]):
                box["heading"] = turned = float(box["heading"])
            area = rectangle(where, float(length_nmi), float(width_nmi), turned)
        data = self.doc.flight(flight)
        box.update(id=new_id(), flight=data["id"],
                   area=[[round(float(a), 6), round(_wrap(float(b)), 6)] for a, b in area])
        boxes = self.doc.data["boxes"]
        box["name"] = str(box.get("name") or unique("Box", (b["name"] for b in boxes)))
        if box["altitude_ft"] is None and box["pixel_m"] is None and box["agl_ft"] is None:
            box["altitude_ft"] = self._altitude(flight)
        steps = self._box_lines(box)
        boxes.append(box)
        return {**self.add_steps(flight, steps, at), "box": box["id"]}

    def set_box(self, box: str, values: dict[str, Any]) -> dict[str, Any]:
        """Change a flight box and draw its lines again."""
        found = self.box(box)
        for key, value in values.items():
            if key not in _BOX_KEYS:
                raise HyPlanValueError(f"A flight box has no setting {key!r}.")
            found[key] = BOX_DEFAULTS.get(key, found.get(key)) if value in (None, "") else value
        return self.redraw_box(box)

    def redraw_box(self, box: str) -> dict[str, Any]:
        """Replace a box's lines, undoing any change made to them one by one."""
        found = self.box(box)
        data = self.doc.flight(found["flight"])
        mine = data["steps"]
        old = [i for i, s in enumerate(mine) if s.get("box") == box]
        lines = self._box_lines(found)
        keep = [s for s in mine if s.get("box") != box]
        if old:
            keep[old[0]:old[0]] = lines
            data["steps"] = keep
            return {"steps": list(range(old[0], old[0] + len(lines)))}
        return self.add_steps(data["id"], lines)

    def delete_box(self, box: str, lines: bool = True) -> None:
        """Remove a flight box, with its lines or leaving them as ordinary lines."""
        found = self.box(box)
        self.doc.data["boxes"].remove(found)
        data = self.doc.flight(found["flight"])
        if lines:
            data["steps"] = [s for s in data["steps"] if s.get("box") != box]
        for step in data["steps"]:
            if step.get("box") == box:
                del step["box"]

    def _box_heading(self, box: dict[str, Any]) -> float | None:
        heading = box["heading"]
        if heading == "long":
            return None
        if heading == "sun":
            return self._sun_azimuth(box["flight"], box["area"]) % 180.0
        if not _is_number(heading):
            raise HyPlanValueError(f"Heading: {heading!r} is not a number.")
        return float(heading)

    def _sun_azimuth(self, flight: str, area: list[list[float]]) -> float:
        """Direction of the sun from the middle of an area, halfway through the flight."""
        data = self.doc.flight(flight)
        if not data["takeoff_time"]:
            raise HyPlanValueError("Set the takeoff time first; the sun depends on it.")
        when = utc(datetime.datetime.fromisoformat(data["takeoff_time"]))
        flown = self.doc.last_good(data["id"])
        if flown is not None and flown.flight is not None:
            when += (flown.flight.landing_time - flown.flight.takeoff_time) / 2
        return _sun(when, middle(area))[0]

    def _box_lines(self, box: dict[str, Any]) -> list[dict[str, Any]]:
        """The steps that fly a box."""
        corners = box["area"]
        if len(corners) < 3:
            raise HyPlanValueError("An area needs at least three corners.")
        terrain = bool(box["terrain"] or box["agl_ft"] not in (None, ""))
        if terrain:  # elevation data needs the real longitudes
            shift = 0.0
            shape = Polygon([(lon, lat) for lat, lon in _unwrapped(corners)])
            if shape.bounds[0] < -180.0:
                shape = translate(shape, 360.0)
            if shape.bounds[2] > 180.0:
                raise HyPlanValueError(
                    "Lines cannot follow the terrain across the date line. "
                    "Give an altitude above sea level instead.")
        else:
            # Work near longitude 0, so that an area may cross the date line.
            shift = middle(corners)[1]
            shape = _shifted(corners, shift)
        if not shape.is_valid or shape.area == 0.0:
            raise HyPlanValueError("The area's edges cross each other.")
        azimuth = self._box_heading(box)
        sensor = create_sensor(box["sensor"]) if box["sensor"] else None
        if sensor is None and not box["spacing_nmi"]:
            raise HyPlanValueError("Choose a sensor or give a distance between lines.")
        if box["spacing_nmi"]:
            sensor = _EvenSpacing(float(box["spacing_nmi"]) * _NMI)  # type: ignore[assignment]
        assert sensor is not None
        height = box["altitude_ft"]
        agl = box["agl_ft"]
        if box["pixel_m"]:
            find = getattr(sensor, "altitude_agl_for_ground_sample_distance", None)
            try:
                above = find(float(box["pixel_m"]) * ureg.meter)  # type: ignore[misc]
            except TypeError:
                raise HyPlanValueError("This sensor has no single pixel size.") from None
            height = above.m_as(ureg.foot)
            if terrain:
                agl = height
        altitude = float(height or agl) * ureg.foot
        common: dict[str, Any] = {
            "box_name": box["name"], "start_numbering": int(box["first"]),
            "overlap": 0.0 if box["spacing_nmi"] else float(box["overlap"]),
            "alternate_direction": bool(box["alternate"]), "clip_to_polygon": bool(box["clip"])}
        if terrain:
            if box["spacing_nmi"]:
                raise HyPlanValueError(
                    "To follow the terrain, choose a sensor instead of a distance between lines.")
            lines = box_around_polygon_terrain(
                sensor, altitude, shape, azimuth,  # type: ignore[arg-type]
                target_agl=None if agl in (None, "") else float(agl) * ureg.foot, **common)
        else:
            lines = box_around_polygon(
                sensor, altitude, shape, azimuth, **common)  # type: ignore[arg-type]
        if not lines:
            raise HyPlanValueError("No lines fit in this area.")
        if len(lines) > 500:
            raise HyPlanValueError(f"That makes {len(lines)} lines; widen the spacing.")
        steps = []
        for line in lines:
            step = step_from_object(line)
            for key in ("from", "to"):
                step[key] = [round(step[key][0], 6), round(_wrap(step[key][1] + shift), 6)]
            if box.get("id"):
                step["box"] = box["id"]
            steps.append(step)
        return steps

    def best_heading(self, box: str, step_deg: float = 15.0) -> dict[str, Any]:
        """Turn a box to the heading that makes the whole flight shortest.

        Plans the flight at every heading, along and across the area's long
        side, and at the heading it has now, flying the box's lines in order.
        """
        found = self.box(box)
        data = self.doc.flight(found["flight"])
        rectangle_ = minimum_rotated_rectangle(
            Polygon([(lon, lat) for lat, lon in _unwrapped(found["area"])]))
        along = rectangle_dimensions(rectangle_)[2] % 180.0
        before = found["heading"]
        now = self._box_heading(found)
        # "long" itself is tried, because its degrees can need one line more.
        headings: list[tuple[Any, float]] = [
            ("long", along), (round((along + 90.0) % 180.0, 1), (along + 90.0) % 180.0),
            *((h, h) for h in np.arange(0.0, 180.0, max(5.0, float(step_deg))).tolist())]
        if now is not None:
            headings.insert(0, (now, now))
        tried: list[tuple[float, Any, float]] = []
        kept = data["steps"]
        try:
            for heading, degrees in headings:
                data["steps"], found["heading"] = list(kept), heading
                try:
                    self.redraw_box(box)
                    flown = self.doc._fly(data)
                except HyPlanValueError:
                    continue
                if not flown.problem and flown.flight is not None:
                    tried.append((flown.flight.duration.m_as(ureg.minute), heading, degrees))
        finally:
            data["steps"], found["heading"] = kept, before
        if not tried:
            raise HyPlanValueError("The flight cannot be flown with this box at any heading.")
        best, worst = (pick(tried, key=lambda t: t[0]) for pick in (min, max))
        found["heading"] = best[1]
        result = self.redraw_box(box)
        return {**result, "message": (
            f"{best[2]:.0f}° is the fastest heading: {_hours(best[0])} in all. "
            f"The slowest, {worst[2]:.0f}°, would take {_hours(worst[0])}.")}

    def box_report(self, box: str) -> dict[str, Any]:
        """How well a box's lines cover its area."""
        found = self.box(box)
        lines = [s for s in self._steps(found["flight"]) if s.get("box") == box]
        shape = Polygon([(lon, lat) for lat, lon in _unwrapped(found["area"])])
        length = sum(_inv(tuple(s["from"]), tuple(s["to"]))[1] for s in lines
                     if isinstance(s["from"], list) and isinstance(s["to"], list)) / _NMI
        out: dict[str, Any] = {"lines": len(lines), "line_nmi": round(length, 1), "covered": None}
        if found["sensor"]:
            sensor = create_sensor(found["sensor"])
            swaths = []
            for line in self._lines(found["flight"], box).values():
                swath = generate_swath_polygon(
                    line, sensor, along_precision=2000.0, terrain_aware=False)  # type: ignore[arg-type]
                base = shape.centroid.x
                swaths.append(Polygon([
                    (base + _wrap(x - base), y) for x, y, *_ in swath.exterior.coords]).buffer(0))
            out["covered"] = round(
                100.0 * unary_union(swaths).intersection(shape).area / shape.area, 1)
        return out

    # -- optimization --------------------------------------------------

    def optimize(
        self, flight: str, steps: list[int] | None = None, method: str = "best",
        split: bool = False, max_hours: float | None = None, per_day_hours: float | None = None,
        refuel_hours: float = 0.5, seconds: float = 5.0,
    ) -> dict[str, Any]:
        """Put lines, points and patterns in a quicker order, turning lines around if it helps.

        Args:
            flight: The flight.
            steps: Steps to reorder; by default all that are not inside a
                repeat or condition.
            method: ``best`` uses OR-Tools if it is installed; ``quick`` does
                not.
            split: Divide the work into as many flights as the aircraft's
                endurance needs.  New flights are added for the rest, and
                for ferries between airports.  A flight box whose lines end up
                in several flights is dropped, and its lines stay.
            max_hours: Longest flight, when splitting; by default the
                aircraft's endurance.
            per_day_hours: Most flying in a day, when splitting.
            refuel_hours: Time on the ground between flights of a day.
            seconds: How long ``best`` may look.
        """
        data = self.doc.flight(flight)
        mine = data["steps"]
        chosen = [i for i in sorted(set(steps or range(len(mine)))) if mine[i]["do"] in
                  ("line", "waypoint", "pattern")]
        inside = _in_blocks(mine)
        fixed = [i for i in chosen if i in inside]
        if fixed and (steps or split):
            raise HyPlanValueError(
                f"Step {fixed[0] + 1} is inside a repeat or condition, so it cannot be moved. "
                "Choose only steps outside, or take the repeat or condition away first.")
        chosen = [i for i in chosen if i not in inside]
        if not chosen:
            raise HyPlanValueError("There are no lines, points or patterns to order.")
        if len(chosen) < 2 and not split:
            raise HyPlanValueError("There are fewer than two lines, points or patterns to order.")
        script = self.doc.script(data)
        if script.start is None or isinstance(script.start, Waypoint):
            raise HyPlanValueError("Optimizing needs a departure airport.")
        run = self.doc.flown(flight).run
        landed = run.builder.return_airport if run is not None and run.builder is not None else None
        home = landed or script.finish or script.start
        objects = self._objects(flight, chosen)
        items = [objects[i] for i in chosen]
        for i, item in objects.items():
            if isinstance(item, FlightLine):
                item.site_name = f"#{i}"
        _set_headings(items, [mine[i] for i in chosen])
        numbers = {id(item): i for i, item in objects.items()}
        aircraft = self.doc.aircraft(data["aircraft"])
        takeoff = utc(datetime.datetime.fromisoformat(data["takeoff_time"])) \
            if data["takeoff_time"] else None
        limits: dict[str, Any] = {"max_endurance": 1e4, "max_daily_flight_time": 1e4, "max_days": 1}
        if split:
            limits = {"max_endurance": float(max_hours) if max_hours else None,
                      "max_daily_flight_time": float(per_day_hours) if per_day_hours else None}
        airports = [script.start] if home.icao_code == script.start.icao_code \
            else [script.start, home]
        common = {"refuel_time": float(refuel_hours), "takeoff_time": takeoff,
                  **self.doc.wind(data), **limits}
        found, how = self._optimizer(aircraft, items, airports, script.start, home, method,
                                     float(seconds), common)
        sorties = [s for s in found["sorties"] if not s.is_ferry]
        left = len(items) - sum(len(s.flight_sequence) for s in sorties)
        if not sorties:
            raise HyPlanValueError("No order was found in which this can be flown.")
        placed = [[self._origin(item, numbers, objects) for item in s.flight_sequence]
                  for s in sorties]
        # A moved step must mean the same in its new place, so an expression that
        # would not is replaced by its value.
        fresh, here = _Values(script.places), _Values(script.places)
        if not any(s["do"] in _SETTERS for s in mine[chosen[0]:]):
            here = next(v for i, _, v in self._replay(script) if i == chosen[0])
        else:  # nor can a place be named if a step gives that name another meaning
            names = {str(s.get(k) or "").strip().lstrip("$").upper()
                     for s in mine for k in ("variable", "place")}
            for name in [n for n in here.positions if n.upper() in names]:
                del here.positions[name]

        def moved(i: int, turned: bool, known: _Values) -> dict[str, Any]:
            new = _with_values(mine[i], objects[i], known)
            if turned:
                new["from"], new["to"] = new["to"], new["from"]
            return new

        orders = [[moved(i, turned, fresh if n else here) for i, turned in order]
                  for n, order in enumerate(placed)]
        if not split:
            if left:
                raise HyPlanValueError(f"{left} of the steps could not be placed.")
            return self._keep_if_shorter(
                data, chosen, orders[0], [objects[i] for i, _ in placed[0]], how)
        done = {i for order in placed for i, _ in order}
        missing = [moved(i, False, here) for i in chosen if i not in done]
        return self._split(
            data, chosen, orders, found["sorties"], takeoff, float(refuel_hours), missing, how)

    @staticmethod
    def _optimizer(
        aircraft: Aircraft, items: list[Any], airports: list[Any], start: Any, home: Any,
        method: str, seconds: float, common: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        if method == "best":
            try:
                import ortools  # noqa: F401
            except ImportError:
                pass
            else:
                return optimize_route(
                    aircraft, items, airports, start, home, time_limit=seconds, **common), "OR-Tools"
        return greedy_optimize(aircraft, items, airports, start, home, **common), "the quick method"

    @staticmethod
    def _origin(
        item: Any, numbers: dict[int, int], objects: dict[int, Any],
    ) -> tuple[int, bool]:
        """The step that an optimized item came from, and whether it was turned around."""
        if not isinstance(item, FlightLine):
            return numbers[id(item)], False
        i = int(str(item.site_name).lstrip("#"))
        start = objects[i].lat1, objects[i].lon1
        return i, _inv(start, (item.lat1, item.lon1))[1] > _inv(start, (item.lat2, item.lon2))[1]

    def _keep_if_shorter(
        self, data: dict[str, Any], chosen: list[int], order: list[dict[str, Any]],
        wanted: list[Any], how: str,
    ) -> dict[str, Any]:
        before = self.doc.flown(data["id"])
        kept = list(data["steps"])
        for i, step in zip(chosen, order, strict=True):
            data["steps"][i] = step
        after = self.doc.flown(data["id"])
        if after.problem:
            data["steps"] = kept
            raise HyPlanValueError(f"The new order cannot be flown: {after.problem}")
        # A step without a speed of its own takes the usual one where it now is.
        new_objects = self._objects(data["id"], chosen)
        for i, item in zip(chosen, wanted, strict=True):
            old_step, new_step = step_from_object(item), step_from_object(new_objects[i])
            if any(abs((old_step.get(k) or 0.0) - (new_step.get(k) or 0.0)) > 0.01
                   for k in ("altitude_ft", "speed_kt", "hold_min")):
                data["steps"] = kept
                raise HyPlanValueError(
                    "The new order would move a step past a change of the usual settings, which "
                    "would change its speed. Give each step its own speed, or choose only steps "
                    "on one side of that change.")
        if before.flight is None or before.problem or after.flight is None:
            return {"steps": chosen, "message": f"Ordered with {how}."}
        old, new = (f.duration.m_as(ureg.minute) for f in (before.flight, after.flight))
        if new > old - 0.05:
            data["steps"] = kept
            return {"steps": chosen, "message": "No quicker order was found, so nothing changed."}
        return {"steps": chosen, "message": (
            f"{old - new:.0f} min shorter: {_hours(new)} instead of {_hours(old)}, with {how}.")}

    def _split(
        self, data: dict[str, Any], chosen: list[int], orders: list[list[dict[str, Any]]],
        sorties: list[Any], takeoff: datetime.datetime | None, refuel: float,
        missing: list[dict[str, Any]], how: str,
    ) -> dict[str, Any]:
        """Give each sortie a flight of its own; the first with work stays in this one."""
        rest = [s for i, s in enumerate(data["steps"]) if i not in chosen]
        before = min(chosen)
        main = next(n for n, s in enumerate(sorties) if not s.is_ferry)
        work = iter(orders)
        flights: list[str] = []
        base = data["name"]
        ready, day = takeoff, sorties[0].day
        for number, sortie in enumerate(sorties):
            order = [step_from_object(w) for w in sortie.flight_sequence] \
                if sortie.is_ferry else next(work)
            new: dict[str, Any] = {
                "start": sortie.takeoff_airport.icao_code,
                "finish": sortie.return_airport.icao_code if sortie.return_airport else None}
            if number and takeoff is not None and ready is not None:
                if sortie.day != day:
                    day = sortie.day
                    ready = max(ready, takeoff + datetime.timedelta(days=day - 1))
                new["takeoff_time"] = ready.replace(microsecond=0).isoformat()
            if number == main:
                if new["finish"]:  # a landing step decides over the flight's setting
                    rest = [{**s, "at": new["finish"]} if s["do"] == "land" else s for s in rest]
                data.update(new, steps=[*rest[:before], *order, *missing, *rest[before:]])
                flights.append(data["id"])
            else:
                used = [f["color"] for f in self.doc.flights]
                name = f"{base} {number + 1}{' ferry' * sortie.is_ferry}"
                new.update(
                    id=new_id(), steps=order, versions=[],
                    name=unique(name, (f["name"] for f in self.doc.flights)),
                    color=next((c for c in COLORS if c not in used), COLORS[number % len(COLORS)]))
                # A ferry to where the work starts comes before this flight.
                at = self.doc.flights.index(data) if number < main else len(self.doc.flights)
                self.doc.flights.insert(at, {**data, **new})
                flights.append(new["id"])
            if ready is not None:
                # The plan can be longer than the estimate.
                hours = float(sortie.estimated_time)
                flown = self.doc.flown(flights[-1]).flight
                if flown is not None:
                    hours = max(hours, flown.duration.m_as(ureg.hour))
                ready += datetime.timedelta(hours=hours + refuel, seconds=1)
        days = len({s.day for s in sorties})
        ferries = sum(s.is_ferry for s in sorties)
        message = (f"Needs {len(sorties)} flight{'s' * (len(sorties) > 1)} over {days} "
                   f"day{'s' * (days > 1)}, found with {how}.")
        if ferries:
            message += f" {ferries} of them only move{'s' * (ferries == 1)} the aircraft."
        if missing:
            message += f" {len(missing)} could not be reached in time and stayed in {base}."
        # A box draws its lines in one flight, so a divided one becomes ordinary lines.
        away = [s for order in orders[1:] for s in order if s.get("box")]
        for key in dict.fromkeys(s["box"] for s in away):
            for box in [b for b in self.doc.data["boxes"] if b["id"] == key]:
                self.delete_box(key, lines=False)
                message += f" The lines of {box['name']} are now ordinary lines."
        for step in away:
            del step["box"]
        return {"flights": flights, "message": message}

    # -- lines ---------------------------------------------------------

    @staticmethod
    def _replay(script: FlightScript) -> Iterator[tuple[int, dict[str, Any], _Values]]:
        """Each step, with the variables, places and usual settings it finds.

        Nothing is flown, so values that depend on where the aircraft is are
        not known, nor those set inside a block once it has ended.
        """
        runner = _Runner(script, None)  # type: ignore[arg-type]
        values = runner.values
        values.state = lambda name: None
        inside = _in_blocks(script.steps)
        doubtful: set[str] = set()

        def forget(names: set[str]) -> None:
            for known in (values.variables, values.positions, values.usual):
                for key in [k for k in known if k.upper() in names]:
                    del known[key]

        for i, step in enumerate(script.steps):
            if i not in inside or step["do"] in ("else", *_BLOCKS.values()):
                forget(doubtful)
                doubtful = set()
            values.step = step
            yield i, step, values
            if step["do"] == "for":  # the count goes on changing
                forget({str(step.get("variable") or "").strip().lstrip("$").upper()})
            if step["do"] not in _SETTERS:
                continue
            values.step = step
            names = {k.upper() for k in step} if step["do"] == "defaults" else {
                str(step.get(k) or "").strip().lstrip("$").upper() for k in ("variable", "place")}
            if i in inside:
                doubtful |= names
            try:
                getattr(runner, f"do_{step['do']}")()
            except HyPlanValueError:
                forget(names)  # an older value would be wrong

    def _flown_lines(self, flight: str) -> dict[int, list[FlightLine]]:
        """Lines of a flight with maneuvers by step, one for each time it was flown."""
        run = self.doc.flown(flight).run
        out: dict[int, list[FlightLine]] = {}
        if run is not None and run.builder is not None:
            mine = self._steps(flight)
            marks = [m.step for m in run.marks if mine[m.step]["do"] == "line"]
            lines = [x for x in run.sequence if isinstance(x, FlightLine)]
            for i, line in zip(marks, lines, strict=False):
                out.setdefault(i, []).append(line)
        return out

    def _objects(self, flight: str, wanted: list[int]) -> dict[int, Any]:
        """The HyPlan objects that steps fly, with their expressions worked out.

        Lines are taken as flown where the flight gets that far, the first
        time if repeated.
        """
        flown = self._flown_lines(flight)
        plain = _Values({})
        out = {}
        for i, step, values in self._replay(self.doc.script(self.doc.flight(flight))):
            if i not in wanted:
                continue
            if i in flown:
                plain.step = {**step, **step_from_object(flown[i][0])}
                values = plain
            try:
                out[i] = _object(values)
            except (HyPlanValueError, KeyError, TypeError) as e:
                raise HyPlanValueError(f"Step {i + 1}: {e}") from e
        return out

    def _lines(self, flight: str, box: str | None = None) -> dict[int, FlightLine]:
        """Flight lines by step."""
        return self._objects(flight, [
            i for i, s in enumerate(self._steps(flight))
            if s["do"] == "line" and box in (None, s.get("box"))])

    def add_line(
        self, flight: str, at: str | list[float], length_nmi: float, heading: float,
        from_center: bool = True, toward_sun: bool = False, altitude_ft: Any = None,
        name: str = "", before: int | None = None,
    ) -> dict[str, Any]:
        """Add a flight line by its middle or start, length and heading.

        With *toward_sun* the heading is measured from the sun's direction
        at takeoff plus half the flight, so 0 flies toward it and 90 across.
        """
        where = self.find(at) if isinstance(at, str) else (float(at[0]), float(at[1]))
        bearing = float(heading)
        if toward_sun:
            bearing += self._sun_azimuth(flight, [list(where)])
        meters = float(length_nmi) * _NMI
        start = _offset(where, -meters / 2, bearing) if from_center else where
        end = _offset(where, meters / 2 if from_center else meters, bearing)
        step: dict[str, Any] = {
            "do": "line", "from": _round(start), "to": _round(end),
            "altitude_ft": self._altitude(flight, altitude_ft)}
        if name:
            step["name"] = name
        return self.add_steps(flight, [step], before)

    def change_lines(
        self, flight: str, steps: list[int], action: str, **values: Any,
    ) -> dict[str, Any]:
        """Change flight lines with HyPlan's own line tools.

        ==============  ==================================================
        *action*        *values*
        ==============  ==================================================
        ``lengthen``    ``start_nmi`` and ``end_nmi``; negative shortens
        ``sideways``    ``distance_nmi`` to the right; negative is left
        ``turn``        ``angle`` about each line's middle
        ``split``       ``max_nmi`` for each piece, and ``gap_nmi``
        ``clip``        ``area``: id of a marked area or flight box
        ``copies``      ``count`` more lines, ``spacing_nmi`` apart; or
                        by ``sensor`` and ``overlap``
        ==============  ==================================================

        Pieces and copies of a flight box's line belong to the box too, so
        drawing the box again replaces them.
        """
        mine = self._steps(flight)
        chosen = [i for i in sorted(steps) if mine[i]["do"] == "line"]
        if not chosen:
            raise HyPlanValueError("Choose one or more flight lines.")
        for i, flown in self._flown_lines(flight).items():
            first = flown[0]
            if i in chosen and any(
                    _inv((first.lat1, first.lon1), (other.lat1, other.lon1))[1] > 1.0
                    or _inv((first.lat2, first.lon2), (other.lat2, other.lon2))[1] > 1.0
                    for other in flown[1:]):
                raise HyPlanValueError(
                    f"Step {i + 1} is flown in a different place each time, so this tool cannot "
                    "change it. Change its start and end instead.")
        lines = self._objects(flight, chosen)
        changed: dict[int, list[dict[str, Any]]] = {}
        for i in chosen:
            new = self._changed(lines[i], action, values)
            out = []
            for n, piece in enumerate(new, start=1):
                step = {**mine[i], "from": _round((piece.lat1, piece.lon1)),
                        "to": _round((piece.lat2, piece.lon2))}
                if len(new) > 1:
                    step["name"] = f"{mine[i].get('name') or 'Line'} {n}"
                out.append(step)
            changed[i] = out
        result: list[dict[str, Any]] = []
        selected: list[int] = []
        for i, step in enumerate(mine):
            for new_step in changed.get(i, [step]):
                if i in changed:
                    selected.append(len(result))
                result.append(new_step)
        if not selected:
            raise HyPlanValueError("None of these lines reach into the area.")
        self.doc.flight(flight)["steps"] = result
        return {"steps": selected, "select": [
            r for k in selected for r in self._step_refs([result[k]], k)]}

    def _changed(self, line: FlightLine, action: str, values: dict[str, Any]) -> list[FlightLine]:
        def nmi(key: str) -> Any:
            return float(values.get(key) or 0.0) * ureg.nautical_mile

        if action == "lengthen":
            total = line.length.m_as("nautical_mile") + sum(
                float(values.get(k) or 0.0) for k in ("start_nmi", "end_nmi"))
            if total <= 0:
                raise HyPlanValueError("That would leave nothing of the line.")
            return [line.offset_along(-nmi("start_nmi"), nmi("end_nmi"))]
        if action == "sideways":
            return [line.offset_across(nmi("distance_nmi"))]
        if action == "turn":
            return [line.rotate_around_midpoint(float(values.get("angle") or 0.0))]
        if action == "split":
            if not values.get("max_nmi"):
                raise HyPlanValueError("Give the longest a piece may be.")
            return line.split_by_length(nmi("max_nmi"), nmi("gap_nmi") if values.get("gap_nmi") else None)
        if action == "clip":
            # Work near longitude 0, as for a box.
            area = self._area(str(values.get("area")))
            shift = middle(area)[1]
            near = _moved(line, -shift)
            if abs(near.lon1 - near.lon2) > 180.0:  # on the other side of the earth
                return []
            return [_moved(piece, shift)
                    for piece in near.clip_to_polygon(_shifted(area, shift)) or []]
        if action == "copies":
            count = int(values.get("count") or 0)
            if not 0 < count <= 200:
                raise HyPlanValueError("Give how many more lines to add, up to 200.")
            if values.get("sensor"):
                assert line.altitude_msl is not None
                swath = create_sensor(values["sensor"]).swath_width(line.altitude_msl)  # type: ignore[attr-defined]
                gap = swath * (1.0 - float(values.get("overlap") or 0.0) / 100.0)
            elif values.get("spacing_nmi"):
                gap = nmi("spacing_nmi")
            else:
                raise HyPlanValueError("Give a distance between lines or choose a sensor.")
            lines = [line]
            for n in range(1, count + 1):
                new = line.offset_across(n * gap)
                lines.append(new.reverse() if n % 2 else new)
            return lines
        raise HyPlanValueError(f"There is no line tool {action!r}.")

    def _area(self, ref: str) -> list[list[float]]:
        for mark in [*self.doc.data["annotations"], *self.doc.data["boxes"]]:
            if mark["id"] == ref and len(mark.get("area") or mark.get("points") or []) >= 3:
                return mark.get("area") or mark["points"]  # type: ignore[no-any-return]
        raise HyPlanValueError("Choose a marked area or a flight box.")

    def line_report(self, flight: str) -> list[dict[str, Any]]:
        """Length, swath, pixel size, sun and glint of each flight line."""
        data = self.doc.flight(flight)
        flown = self.doc.flown(flight)
        sensor = create_sensor(data["sensor"]) if data["sensor"] else None
        begin = {m.step: m for m in flown.run.marks} if flown.run else {}
        out = []
        for number, (i, line) in enumerate(self._lines(flight).items(), start=1):
            assert line.altitude_msl is not None
            row: dict[str, Any] = {
                "step": i, "name": data["steps"][i].get("name") or f"Line {number}",
                "nmi": round(line.length.m_as("nautical_mile"), 1),
                "heading": round(float(line.az12.magnitude) % 360.0, 1),
                "altitude_ft": round(line.altitude_msl.m_as(ureg.foot))}
            mark = begin.get(i)
            if mark is not None and flown.flight is not None:
                when = flown.flight.takeoff_time + datetime.timedelta(
                    minutes=(mark.start_min + mark.end_min) / 2)
                row["min"] = round(mark.end_min - mark.start_min, 1)
                azimuth, zenith = _sun(when, (line.lat1, line.lon1))
                row["sun_elevation"] = round(90.0 - zenith, 1)
                across = abs((row["heading"] - azimuth + 180.0) % 360.0 - 180.0)
                row["sun_angle"] = round(min(across, 180.0 - across), 1)
                if sensor is not None and zenith < 90.0:
                    try:
                        glint = compute_glint_vectorized(
                            line, sensor, when)  # type: ignore[arg-type]
                        row["glint"] = round(
                            100.0 * fraction_exceeding_glint_threshold(glint, _GLINT_DEG))
                    except (HyPlanError, AttributeError, TypeError):
                        pass
            if sensor is not None:
                try:
                    row["swath_nmi"] = round(
                        sensor.swath_width(line.altitude_msl).m_as("nautical_mile"), 2)  # type: ignore[attr-defined]
                    pixel = sensor.ground_sample_distance(line.altitude_msl)  # type: ignore[attr-defined]
                    row["pixel_m"] = round(pixel.m_as("meter"), 2)
                except (AttributeError, TypeError):
                    pass
            out.append(row)
        return out

    # -- two aircraft and satellites -----------------------------------

    def add_coordinated_line(
        self, flight: str, other: str, center: str, heading: float, length_nmi: float,
        altitude_ft: Any = None, other_altitude_ft: Any = None, meet: bool = True,
    ) -> dict[str, Any]:
        """Add one line for two aircraft, each as long as its speed needs.

        They reach the middle together if *meet* is set, which changes the
        other flight's takeoff.
        """
        where = self.find(center)
        first, second = self.doc.flight(flight), self.doc.flight(other)
        if first is second:
            raise HyPlanValueError("Choose two different flights.")
        heights = self._altitude(flight, altitude_ft), self._altitude(other, other_altitude_ft)
        made = coordinated_line(
            where, float(heading), float(length_nmi) * ureg.nautical_mile,
            self.doc.aircraft(first["aircraft"]), self.doc.aircraft(second["aircraft"]),
            float(heights[0]) * ureg.foot, float(heights[1]) * ureg.foot)
        result: dict[str, Any] = {}
        for data, ends, height in ((first, made["primary"], heights[0]),
                                   (second, made["secondary"], heights[1])):
            step = {"do": "line", "from": _round((ends[0].latitude, ends[0].longitude)),
                    "to": _round((ends[1].latitude, ends[1].longitude)),
                    "altitude_ft": height, "name": "Joint line"}
            added = self.add_steps(data["id"], [step])
            result = result or added
        if meet:
            self.meet(second["id"], first["id"], f"{where[0]}, {where[1]}")
        return result

    def add_releases(
        self, flight: str, steps: list[int], spacing_nmi: float, prefix: str = "DS",
    ) -> dict[str, Any]:
        """Mark evenly spaced dropsonde releases along flight lines."""
        if float(spacing_nmi) <= 0:
            raise HyPlanValueError("Give the distance between releases.")
        mine = self._steps(flight)
        marks = self.doc.data["annotations"]
        used = (re.fullmatch(rf"{re.escape(prefix)}(\d+)", m["name"]) for m in marks)
        number, refs = max((int(m[1]) for m in used if m), default=0), []
        lines = [i for i in sorted(steps) if mine[i]["do"] == "line"]
        if not lines:
            raise HyPlanValueError("Choose one or more flight lines.")
        every = self._objects(flight, lines)
        aircraft = self.doc.aircraft(self.doc.flight(flight)["aircraft"])
        for i in lines:
            for release in releases_along_flight_line(
                    every[i], aircraft=aircraft, spacing=float(spacing_nmi) * ureg.nautical_mile):
                number += 1
                mark = {"id": new_id(), "kind": "dropsonde", "name": f"{prefix}{number:02d}", "note": "",
                        "flight": self.doc.flight(flight)["id"],
                        "points": [_round((release.waypoint.latitude, release.waypoint.longitude))]}
                marks.append(mark)
                refs.append(f"a:{mark['id']}:0")
        return {"select": refs, "message": f"{len(refs)} releases marked."}

    def find_passes(
        self, flight: str, satellite: str, near: str, days: float = 3.0, daylight: bool = True,
    ) -> list[dict[str, Any]]:
        """Passes of a satellite's ground track or swath over a place."""
        from ..satellites import find_overpasses, get_satellite

        data = self.doc.flight(flight)
        begin = utc(datetime.datetime.fromisoformat(data["takeoff_time"])) \
            if data["takeoff_time"] else datetime.datetime.now(datetime.timezone.utc)
        where = self.find(near)
        region = Polygon([(lon, lat) for lat, lon in _unwrapped(rectangle(where, 60.0, 60.0, 0.0))])
        # find_overpasses looks half a swath around the region but not across the date
        # line, so near it the region is also given as seen from the other side.
        reach = get_satellite(satellite).swath_width_km / 2.0 / 111.0
        regions = [region]
        if region.bounds[2] + reach > 180.0:
            regions.append(translate(region, -360.0))
        if region.bounds[0] - reach < -180.0:
            regions.append(translate(region, 360.0))
        rows = [row for part in regions for row in find_overpasses(
            satellite, part, begin, begin + datetime.timedelta(days=float(days))).itertuples()]
        out: list[dict[str, Any]] = []
        for row in rows:
            if daylight and row.solar_zenith_at_center > 90.0:
                continue
            track = np.array(row.ground_track.coords)
            k = int(np.argmin([_inv(where, (lat, lon))[1] for lon, lat, *_ in track]))
            a, b = track[max(0, k - 1)], track[min(len(track) - 1, k + 1)]
            span = row.pass_end - row.pass_start
            out.append({
                "satellite": row.satellite_name, "time": (
                    row.pass_start + span * (k / max(1, len(track) - 1))).isoformat()[:19] + "+00:00",
                "away_nmi": round(_inv(where, (track[k][1], track[k][0]))[1] / _NMI, 1),
                "heading": round(_inv((a[1], a[0]), (b[1], b[0]))[0], 1),
                "lat": float(track[k][1]), "lon": float(track[k][0]),
                "sun_elevation": round(90.0 - row.solar_zenith_at_center, 1)})
        if len(regions) == 1:
            return out
        # A pass across the date line was found in two parts; keep the nearer one.
        passes: list[dict[str, Any]] = []
        for one in sorted(out, key=lambda p: p["away_nmi"]):
            when = datetime.datetime.fromisoformat(one["time"])
            if all(abs(when - datetime.datetime.fromisoformat(p["time"])) > _SAME_PASS
                   for p in passes):
                passes.append(one)
        return sorted(passes, key=lambda p: p["time"])

    def add_underflight(
        self, flight: str, at: list[float], heading: float, length_nmi: float = 60.0,
        altitude_ft: Any = None, name: str = "Underflight",
    ) -> dict[str, Any]:
        """Add a line along a satellite's ground track, as from :meth:`find_passes`."""
        return self.add_line(
            flight, at, length_nmi, heading, altitude_ft=altitude_ft, name=name)


class _EvenSpacing:
    """Stands in for a sensor whose swath is the distance wanted between lines."""

    def __init__(self, meters: float):
        self._meters = meters

    def swath_width(self, altitude_agl: Any) -> Any:
        return self._meters * ureg.meter


def _is_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _sun(when: datetime.datetime, where: LatLon) -> tuple[float, float]:
    """Azimuth and zenith angle of the sun, in degrees."""
    azimuth, zenith = sunpos(when.replace(microsecond=0), where[0], where[1])[:2]
    return float(np.ravel(azimuth)[0]), float(np.ravel(zenith)[0])


def _round(where: LatLon) -> list[float]:
    return [round(float(where[0]), 6), round(_wrap(float(where[1])), 6)]


def _hours(minutes: float) -> str:
    whole = round(minutes)
    return f"{whole // 60} h {whole % 60:02d} min"


def _in_blocks(steps: list[dict[str, Any]]) -> set[int]:
    """Steps in a repeat, count or condition, or between a label and a jump to it."""
    inside: set[int] = set()
    depth = 0
    for i, step in enumerate(steps):
        depth += step["do"] in _BLOCKS
        if depth > 0:
            inside.add(i)
        depth = max(0, depth - (step["do"] in _BLOCKS.values()))
    labels = {str(s.get("label", "")).strip().upper(): i
              for i, s in enumerate(steps) if s["do"] == "label"}
    for i, step in enumerate(steps):
        to = labels.get(str(step.get("label", "")).strip().upper())
        if step["do"] == "go_to" and to is not None:
            inside.update(range(min(i, to), max(i, to) + 1))
    return inside


def _with_values(step: dict[str, Any], item: Any, known: _Values) -> dict[str, Any]:
    """A copy of a step that still flies *item* where only *known* is known.

    Expressions that give the same there are kept.
    """
    new = dict(step)
    if step["do"] == "pattern":
        return new
    known.step = step
    for key, value in step_from_object(item).items():
        where = isinstance(value, list)
        if key not in ("altitude_ft", "speed_kt", "hold_min") and not where:
            continue
        try:
            now: Any = known.place(key) if where else known.number(key)
        except HyPlanValueError:
            now = None
        if now is None or (
                _inv(now, (value[0], value[1]))[1] > 1.0 if where else abs(now - value) > 0.01):
            new[key] = _round((value[0], value[1])) if where else round(value, 3)
    if isinstance(step.get("heading"), str) and step["heading"]:
        try:
            now = known.number("heading")
        except HyPlanValueError:
            now = None
        if now is None or abs((now - item.heading + 180.0) % 360.0 - 180.0) > 0.01:
            new["heading"] = round(float(item.heading), 3)
    return new


def _shifted(area: list[list[float]], shift: float) -> Polygon:
    """An area with *shift* taken from its longitudes."""
    return Polygon([(_wrap(lon - shift), lat) for lat, lon in area])


def _moved(line: FlightLine, shift: float) -> FlightLine:
    """A flight line with *shift* added to its longitudes."""
    first, last = (
        Waypoint(w.latitude, _wrap(w.longitude + shift), w.heading, w.altitude_msl, speed=w.speed)
        for w in (line.waypoint1, line.waypoint2))
    return FlightLine(first, last, site_name=line.site_name)


def _unwrapped(area: list[list[float]]) -> list[list[float]]:
    base = area[0][1]
    return [[lat, base + _wrap(lon - base)] for lat, lon in area]


def middle(area: list[list[float]]) -> LatLon:
    """The middle of some positions, also across the date line or a pole."""
    lat, lon = (np.radians([p[i] for p in area]) for i in (0, 1))
    x, y, z = (np.cos(lat) * np.cos(lon)).sum(), (np.cos(lat) * np.sin(lon)).sum(), np.sin(lat).sum()
    return float(np.degrees(np.arctan2(z, np.hypot(x, y)))), float(np.degrees(np.arctan2(y, x)))


def rectangle(center: LatLon, length_nmi: float, width_nmi: float, heading: float) -> list[list[float]]:
    """Corners of a rectangle whose long way lies along *heading*."""
    half = math.hypot(length_nmi, width_nmi) / 2 * _NMI
    lean = math.degrees(math.atan2(width_nmi, length_nmi))
    return [_round(_offset(center, half, heading + turn))
            for turn in (lean, 180.0 - lean, 180.0 + lean, -lean)]


__all__ = ["BOX_DEFAULTS", "SurveyEdits", "middle", "rectangle"]
