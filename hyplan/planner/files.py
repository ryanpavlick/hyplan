"""Opening and writing files for the planner."""

from __future__ import annotations

import datetime
import io
import json
import re
import tempfile
import zipfile
from collections.abc import Callable
from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import exports
from ..airports import Airport, find_nearest_airport
from ..exceptions import HyPlanError, HyPlanValueError
from ..flight_line import FlightLine
from ..instruments import create_sensor
from ..lait import read_lait, to_lait
from ..mission import Mission
from ..moving_lines import (
    MovingLinesAnnotation,
    read_moving_lines,
    read_moving_lines_annotations,
    read_moving_lines_pattern,
)
from ..planning import compute_flight_plan
from ..script import FlightScript, _inv, _offset, _wrap, place_to_dict, resolve_places
from ..swath import generate_swath_polygon
from ..units import ureg
from ..waypoint import Waypoint
from .document import (
    FORMAT,
    PlannerDocument,
    check_places,
    check_steps,
    match_aircraft,
    new_id,
    unique,
)

if TYPE_CHECKING:
    from .document import Flown

__all__ = ["EXPORTS", "export", "open_file"]

_HOME_M = 8000.0
_NMI = 1852.0
_LEAD_IN, _LEAD_OUT = (
    float(signature(compute_flight_plan).parameters[p].default)
    for p in ("start_offset", "end_offset"))
#: HyPlan writes these in the comments of its own workbooks.
_SEGMENTS = {"takeoff", "climb", "transit", "flight_line", "turn", "loiter", "descent", "approach",
             "pattern", "pattern_turn"}
_MARKS = {"dropsonde": "drop_sonde", "point": "free_form", "area": "polygon"}


# ----------------------------------------------------------------------
# Opening
# ----------------------------------------------------------------------

def open_file(
    doc: PlannerDocument, filename: str, data: bytes, aircraft: str | None = None,
) -> dict[str, Any]:
    """Open a file into the document.

    HyPlan planner files replace the document.  HyPlan scripts, Moving
    Lines workbooks and Goddard flights are added as flights, Goddard
    macros as macros.  A Moving Lines pattern needs values first, so its
    description is returned as ``{"pattern": ...}``.

    Args:
        doc: The document.
        filename: Name of the file; its ending decides how it is read.
        data: The contents.
        aircraft: Aircraft for files that do not say which.

    Returns:
        ``message``, and ``flights`` with the ids that were added.

    Raises:
        HyPlanValueError: If it is not a file the planner can read.
    """
    name = Path(filename).name
    ending = name.lower().rsplit(".", 1)[-1]
    if ending == "json":
        return _open_json(doc, name, data, aircraft)
    if ending == "xlsx":
        return _open_moving_lines(doc, name, data, aircraft)
    if ending in ("flt", "mflt"):
        text = data.decode("utf-8", errors="replace")
        if not re.search(r"^\s*(begin|end)\s", text, re.MULTILINE | re.IGNORECASE):
            pattern = read_moving_lines_pattern(name, text)
            return {"message": "", "pattern": {
                "filename": name, "text": text, "name": pattern.name, "notes": pattern.notes,
                "variables": pattern.variables}}
        return _open_lait(doc, name, data, aircraft, macro=ending == "mflt")
    raise HyPlanValueError(f"The planner cannot open {name}.")


def _with_file(name: str, data: bytes, read: Callable[[Path], Any]) -> Any:
    """Give *read* the data as a file on disk."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / re.sub(r"[^\w. -]", "_", name)
        path.write_bytes(data)
        return read(path)


def _open_json(
    doc: PlannerDocument, name: str, data: bytes, aircraft: str | None,
) -> dict[str, Any]:
    try:
        content = json.loads(data)
    except (ValueError, RecursionError):
        content = None
    kind = content.get("format") if isinstance(content, dict) else None
    if kind == FORMAT:
        if content.get("format_version", 1) not in (1, None):
            raise HyPlanValueError(f"{name} was made by a newer HyPlan.")
        doc.data = doc._complete(content)
        return {"message": f"Opened {name}.", "replaced": True,
                "flights": [f["id"] for f in doc.flights]}
    if kind == "hyplan-script":
        flight = doc.add_flight(_script(name, content), aircraft or "NASA_ER2")
        return {"message": f"Added {flight['name']}.", "flights": [flight["id"]]}
    raise HyPlanValueError(f"{name} is not a HyPlan flight.")


def _script(name: str, content: dict[str, Any]) -> FlightScript:
    """A script file's content, if it can be read."""
    check_steps(content.get("steps", []), name)
    check_places(content.get("places", {}))
    try:
        script = FlightScript.from_dict(content)
        script.name = str(script.name)
        resolve_places(script.places)  # one bad place would stop every flight
    except HyPlanError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise HyPlanValueError(f"{name} cannot be read: {type(e).__name__}: {e}") from e
    return script


def _aircraft_named(doc: PlannerDocument, text: str, chosen: str | None) -> str | None:
    """The aircraft a file names; the chosen one if it is of that same type."""
    kind = match_aircraft(text)
    if kind and chosen and doc.aircraft(kind).aircraft_type == doc.aircraft(chosen).aircraft_type:
        return chosen
    return kind


def _near_airport(point: Waypoint) -> Airport | None:
    """The airport, if this point is on the ground at one."""
    try:
        airport = Airport(find_nearest_airport(point.latitude, point.longitude))
    except (HyPlanError, TypeError):
        return None
    away = _inv((point.latitude, point.longitude), (airport.latitude, airport.longitude))[1]
    assert point.altitude_msl is not None
    field = airport.elevation or 0.0 * ureg.foot
    low = (point.altitude_msl - field).m_as(ureg.foot) < 1500.0
    return airport if away < _HOME_M and low else None


def _open_moving_lines(
    doc: PlannerDocument, name: str, data: bytes, aircraft: str | None,
) -> dict[str, Any]:
    flights, marks = _with_file(name, data, lambda path: (
        read_moving_lines(path), read_moving_lines_annotations(path)))
    if not doc.flights:
        campaign = next((f.campaign for f in flights if f.campaign), "")
        doc.data["name"] = campaign or Path(name).stem
    added: dict[str, str] = {}
    guessed = []
    for flight in flights:
        points = list(flight.waypoints)
        comments = list(flight.comments) + [""] * len(points)
        start: Airport | Waypoint | None = _near_airport(points[0]) or points[0]
        finish = _near_airport(points[-1]) if len(points) > 1 else None
        kind = _aircraft_named(doc, flight.name, aircraft)
        if kind is None:
            kind = aircraft or "NASA_ER2"
            guessed.append(flight.name)
        first, last = 1, len(points) - (finish is not None)
        if isinstance(start, Waypoint) and comments[1] == "flight_line":
            first, start = 0, None  # the flight starts on a line
        # HyPlan's own climb and descent points would be flown twice.
        elif not isinstance(start, Waypoint):
            while first < last and comments[first] == "takeoff":
                first += 1
        if finish is not None:
            while first < last and comments[last - 1] in ("descent", "approach"):
                last -= 1
                if comments[last] == "descent" and first < last and _inv(
                        (points[last - 1].latitude, points[last - 1].longitude),
                        (points[last].latitude, points[last].longitude))[1] < _NMI:
                    last -= 1
        script = FlightScript.from_sequence(
            points[first:last], name=flight.name, start=start, finish=finish,
            takeoff_time=flight.takeoff_time)
        script.steps = _with_lines(script.steps, comments[first:last])
        added[flight.name] = doc.add_flight(script, kind)["id"]
    back = {v: k for k, v in _MARKS.items()}
    for mark in marks:
        doc.data["annotations"].append({
            "id": new_id(), "kind": back.get(mark.kind, "point"), "name": mark.label,
            "note": mark.comment, "flight": added.get(mark.flight),
            "points": [list(p) for p in mark.points]})
    message = f"Added {', '.join(added)} from Moving Lines."
    if guessed:
        message += f" Choose the aircraft for {', '.join(guessed)}; the file does not say."
    return {"message": message, "flights": list(added.values())}


def _with_lines(steps: list[dict[str, Any]], comments: list[str]) -> list[dict[str, Any]]:
    """Waypoint steps, as lines where a HyPlan workbook says they were lines."""
    out: list[dict[str, Any]] = []
    for step, comment in zip(steps, comments, strict=True):
        step["at"] = [round(v, 6) for v in step["at"]]
        step.pop("heading", None)  # worked out again, so that the points can be moved
        if comment in _SEGMENTS and re.fullmatch(r"H\d{4,5}", step.get("name", "")):
            del step["name"]  # only a number that HyPlan gave it
        before = out[-1] if out else {}
        if comment == "flight_line" and before.get("do") == "waypoint" \
                and "hold_min" not in before and before["altitude_ft"] == step["altitude_ft"]:
            # The plan flew past both ends of the line; take that off again.
            a, b = (before["at"][0], before["at"][1]), (step["at"][0], step["at"][1])
            bearing, meters = _inv(a, b)
            if meters > (_LEAD_IN + _LEAD_OUT) * _NMI:
                a, b = (_offset(a, _LEAD_IN * _NMI, bearing),
                        _offset(a, meters - _LEAD_OUT * _NMI, bearing))
            out[-1] = {"do": "line", "from": [round(v, 6) for v in a],
                       "to": [round(v, 6) for v in b], "altitude_ft": step["altitude_ft"]}
            continue
        if comment and comment not in _SEGMENTS:
            step["comment"] = comment
        out.append(step)
    return out


def _open_lait(
    doc: PlannerDocument, name: str, data: bytes, aircraft: str | None, macro: bool,
) -> dict[str, Any]:
    flight = _with_file(name, data, read_lait)
    script = flight.to_script()
    if macro:
        title = unique(Path(name).stem, doc.data["macros"])
        doc.data["macros"][title] = doc.add_places(
            {n: place_to_dict(p) for n, p in script.places.items()}, script.steps)
        return {"message": f"Added the macro {title}.", "macro": title}
    script.name = Path(name).stem if script.name in ("", "Flight") else script.name
    kind = _aircraft_named(doc, flight.aircraft_type, aircraft)
    known = kind is not None
    added = doc.add_flight(script, kind or aircraft or "NASA_ER2")
    message = f"Added {added['name']} from Goddard's planner."
    if not known:
        message += " Choose its aircraft; HyPlan does not have the one it names."
    return {"message": message, "flights": [added["id"]]}


# ----------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------

def _annotations(doc: PlannerDocument) -> list[MovingLinesAnnotation]:
    names = {f["id"]: f["name"] for f in doc.flights}
    out = []
    for mark in doc.data["annotations"]:
        out.append(MovingLinesAnnotation(
            mark["name"], _MARKS[mark["kind"]], [(p[0], p[1]) for p in mark["points"]],
            names.get(mark.get("flight"), ""), mark.get("note", "")))
    return out


def _pilot(doc: PlannerDocument, flown: Flown, path: Path, options: dict[str, Any]) -> None:
    exports.to_pilot_excel(
        flown.plan, str(path), flown.aircraft, flown.script.takeoff_time, doc.data["name"],
        coord_format=options.get("coord_format") or "DD MM",
        include_mag_heading=bool(options.get("magnetic")))


def _icartt(doc: PlannerDocument, flown: Flown, path: Path, options: dict[str, Any]) -> None:
    exports.to_icartt(
        flown.plan, str(path), pi_name=options.get("pi_name") or "",
        institution=options.get("institution") or "", mission_name=doc.data["name"],
        aircraft=flown.aircraft, takeoff_time=flown.script.takeoff_time)


def _goddard(doc: PlannerDocument, flown: Flown, path: Path, options: dict[str, Any]) -> None:
    aircraft = options.get("goddard_aircraft") or flown.aircraft
    assert aircraft is not None
    try:
        to_lait(flown.script, path, aircraft, mission_name=flown.script.name)
    except HyPlanValueError:  # a step his planner lacks, so write the track instead
        to_lait(flown.plan, path, aircraft, takeoff_time=flown.script.takeoff_time,
                mission_name=flown.script.name)


def _trackair(doc: PlannerDocument, flown: Flown, path: Path, options: dict[str, Any]) -> None:
    exports.to_trackair(flown.plan, str(path), mission_name=doc.data["name"])


def _geojson(doc: PlannerDocument, flown: Flown, path: Path, options: dict[str, Any]) -> None:
    path.write_text(flown.plan.to_json(default=str), encoding="utf-8")


def _simple(write: Callable[..., None]) -> Callable[..., None]:
    def run(doc: PlannerDocument, flown: Flown, path: Path, options: dict[str, Any]) -> None:
        write(flown.plan, str(path), takeoff_time=flown.script.takeoff_time)
    return run


def _briefing(write: Callable[..., None]) -> Callable[..., None]:
    def run(doc: PlannerDocument, path: Path, options: dict[str, Any]) -> None:
        more: dict[str, Any] = {}
        if options.get("sections"):
            more["sections"] = options["sections"]
        swaths = swaths_of(doc)
        if swaths:
            more["swaths"] = [s["polygon"] for s in swaths]
        mission = doc.mission()
        try:
            write(mission, path, mission_name=doc.data["name"], **more)
        except HyPlanError as e:  # the background map needs cartopy and, once, the internet
            if "cartopy" not in str(e):
                raise
            write(mission, path, mission_name=doc.data["name"], basemap=False, **more)
    return run


def _workbook(doc: PlannerDocument, path: Path, options: dict[str, Any]) -> None:
    doc.mission().to_excel(path, doc.data["name"], _annotations(doc))


def _flight_list(doc: PlannerDocument, path: Path, options: dict[str, Any]) -> None:
    doc.mission().summary().to_csv(path, index=False)


def _mission_kml(doc: PlannerDocument, path: Path, options: dict[str, Any]) -> None:
    write_kml(doc, path)


#: key: (label, ending, whether it holds all flights, writer)
EXPORTS: dict[str, tuple[str, str, bool, Callable[..., None]]] = {
    "pptx": ("PowerPoint briefing", "pptx", True, _briefing(exports.to_pptx)),
    "docx": ("Word briefing", "docx", True, _briefing(exports.to_docx)),
    "moving_lines": ("Moving Lines workbook", "xlsx", True, _workbook),
    "kml": ("Google Earth, with places and marks", "kml", True, _mission_kml),
    "summary": ("Table of flights", "csv", True, _flight_list),
    "pilot": ("Pilot waypoint sheet", "xlsx", False, _pilot),
    "foreflight": ("ForeFlight", "csv", False, _simple(exports.to_foreflight_csv)),
    "honeywell": ("Honeywell FMS", "csv", False, _simple(exports.to_honeywell_fms)),
    "er2": ("ER-2 waypoints", "csv", False, _simple(exports.to_er2_csv)),
    "gpx": ("GPX", "gpx", False, _simple(exports.to_gpx)),
    "icartt": ("ICARTT track", "ict", False, _icartt),
    "text": ("Text", "txt", False, _simple(exports.to_txt)),
    "trackair": ("TrackAir", "txt", False, _trackair),
    "goddard": ("Goddard flight planner", "flt", False, _goddard),
    "geojson": ("GeoJSON", "geojson", False, _geojson),
}


def export(
    doc: PlannerDocument, kinds: list[str], flights: list[str] | None = None,
    options: dict[str, Any] | None = None, problems: list[str] | None = None,
) -> dict[str, bytes]:
    """Write files.

    Args:
        doc: The document.
        kinds: Keys of :data:`EXPORTS`.
        flights: Flights to write, for files that hold one; all by default.
            Names that give the same file name get a number.
        options: ``pi_name``, ``institution``, ``coord_format``,
            ``magnetic``, ``sections`` and ``goddard_aircraft`` (the name
            of one that Goddard's planner has), for the files that use them.
        problems: If given, files that cannot be made are described here and
            the others are still written.

    Returns:
        Contents by file name.

    Raises:
        HyPlanValueError: If a flight cannot be flown as it is now, or no
            file can be made.
    """
    failed: list[str] = []
    out: dict[str, bytes] = {}
    chosen = doc.flights if flights is None else [doc.flight(f) for f in flights]
    if not doc.flights:
        raise HyPlanValueError("There are no flights to export.")
    if not chosen and any(k in EXPORTS and not EXPORTS[k][2] for k in kinds):
        raise HyPlanValueError("Choose a flight to export.")

    def clean(text: str) -> str:
        return re.sub(r"[^\w.-]+", "_", text).strip("_") or "flight"

    file_names: dict[str, str] = {}
    for f in chosen:
        file_names.setdefault(f["id"], unique(clean(f["name"]), file_names.values(), "_"))
    with tempfile.TemporaryDirectory() as folder:
        for kind in kinds:
            if kind not in EXPORTS:
                raise HyPlanValueError(f"There is no export {kind!r}.")
            label, ending, together, write = EXPORTS[kind]
            stems: list[tuple[str, Any]] = (
                [(doc.data["name"], None)] if together else [(f["name"], f) for f in chosen])
            for stem, flight in stems:
                name = clean(stem) if flight is None else file_names[flight["id"]]
                path = Path(folder) / f"{name}.{ending}"
                try:
                    if flight is not None:
                        if len(kinds) > 1 or kind != "goddard":
                            path = path.with_name(f"{name}_{kind}.{ending}")
                        flown = doc.flown(flight["id"])
                        if flown.problem:
                            raise HyPlanValueError(f"{flight['name']} cannot be flown: {flown.problem}")
                        write(doc, flown, path, options or {})
                    else:
                        if kind in ("moving_lines", "summary"):
                            path = path.with_name(f"{name}_{kind}.{ending}")
                        write(doc, path, options or {})
                except (HyPlanError, ImportError) as e:
                    if problems is None:
                        raise
                    path.unlink(missing_ok=True)
                    failed.append(f"{label}{f', {stem}' if flight is not None else ''}: {e}")
            for path in sorted(Path(folder).iterdir()):
                # ForeFlight writes a second, one-line file.
                out[path.name] = path.read_bytes()
    if failed and not out:
        raise HyPlanValueError("\n".join(failed))
    if problems is not None:
        problems.extend(failed)
    return out


def zipped(files: dict[str, bytes]) -> bytes:
    """Files as one ZIP archive."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def swaths_of(doc: PlannerDocument, flight: str | None = None) -> list[dict[str, Any]]:
    """Ground covered by each flight line of flights that have a sensor.

    Uses the height above sea level, not above the terrain.
    """
    out = []
    for data in doc.flights:
        if not data.get("sensor") or (flight and data["id"] != flight):
            continue
        sensor = create_sensor(data["sensor"])
        run = doc.flown(data["id"]).run
        for item in run.sequence if run is not None else []:
            lines = [item] if isinstance(item, FlightLine) else list(getattr(item, "lines", {}).values())
            for line in lines:
                out.append({"flight": data["id"], "color": data["color"],
                            "polygon": generate_swath_polygon(
                                line, sensor,  # type: ignore[arg-type]
                                along_precision=2000.0, terrain_aware=False)})
    return out


def write_kml(doc: PlannerDocument, path: Path) -> None:
    """All flights, places and marks as one KML file with times."""
    import simplekml

    mission: Mission = doc.mission()
    kml = simplekml.Kml(name=doc.data["name"], open=1)

    def color(text: str, alpha: str = "ff") -> str:
        return f"{alpha}{text[5:7]}{text[3:5]}{text[1:3]}"

    for data, flight in zip(doc.flights, mission, strict=True):
        folder = kml.newfolder(name=data["name"])
        knots = flight._knots
        line = folder.newlinestring(name=f"{data['name']} track", extrude=0)
        line.altitudemode = simplekml.AltitudeMode.absolute
        # KML has no longitudes past 180, which a track over the date line has.
        line.coords = [(_wrap(lon), lat, ft * 0.3048) for _, lat, lon, ft in knots]
        line.style.linestyle.color, line.style.linestyle.width = color(data["color"]), 3
        moving = folder.newgxtrack(name=f"{data['name']} over time")
        moving.altitudemode = simplekml.AltitudeMode.absolute
        moving.newwhen([
            (flight.takeoff_time + datetime.timedelta(seconds=float(k[0]))).strftime(
                "%Y-%m-%dT%H:%M:%SZ") for k in knots])
        moving.newgxcoord([(_wrap(lon), lat, ft * 0.3048) for _, lat, lon, ft in knots])
        moving.style.linestyle.width = 0
        points = folder.newfolder(name="Waypoints")
        for row in doc.describe_flight(data["id"], sun=False)["rows"]:
            if row["lat"] is None:
                continue
            feet = row["alt_ft"]
            if not isinstance(feet, (int, float)):  # an expression, or not given
                feet = flight._at(row["min"] * 60.0)[0][2] if row.get("min") is not None else 0.0
            point = points.newpoint(
                name=row["name"], coords=[(_wrap(row["lon"]), row["lat"], feet * 0.3048)])
            point.altitudemode = simplekml.AltitudeMode.absolute
            if row.get("min") is not None:
                when = flight.takeoff_time + datetime.timedelta(minutes=row["min"])
                point.description = f"{when:%Y-%m-%d %H:%M} UTC, {feet:,.0f} ft"
    spots = doc.positions()
    if spots:
        folder = kml.newfolder(name="Places")
        for name, (lat, lon) in spots.items():
            folder.newpoint(name=name, coords=[(lon, lat)],
                            description=doc.data["places"][name].get("note", ""))
    if doc.data["annotations"]:
        folder = kml.newfolder(name="Marks")
        for mark in doc.data["annotations"]:
            corners = [(lon, lat) for lat, lon in mark["points"]]
            if mark["kind"] == "area":
                shape = folder.newpolygon(name=mark["name"], outerboundaryis=[*corners, corners[0]])
                shape.style.polystyle.color = "4000d0ff"
            else:
                shape = folder.newpoint(name=mark["name"], coords=corners)
            shape.description = mark.get("note", "")
    kml.save(str(path))

