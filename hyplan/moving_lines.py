"""Read flight plans edited in Moving Lines.

`Moving Lines <https://github.com/samuelleblanc/fp>`_ is an interactive
planner that keeps each flight in an Excel sheet.  Write a plan with
:func:`~hyplan.exports.to_excel`, adjust it there, then read it back here and
pass the waypoints to :func:`~hyplan.planning.compute_flight_plan`.
"""

from __future__ import annotations

import datetime
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

from pyproj import Geod

from .exceptions import HyPlanRuntimeError, HyPlanValueError
from .units import ureg
from .waypoint import Waypoint

__all__ = [
    "MovingLinesAnnotation",
    "MovingLinesFlight",
    "MovingLinesPattern",
    "read_moving_lines",
    "read_moving_lines_annotations",
    "read_moving_lines_pattern",
]

logger = logging.getLogger(__name__)

_GEOD = Geod(ellps="WGS84")
_ANNOTATION_SHEET = "special_points"


@dataclass
class MovingLinesFlight:
    """One flight (sheet) from a Moving Lines workbook."""

    name: str
    """Sheet name."""
    waypoints: list[Waypoint]
    takeoff_time: datetime.datetime | None
    """UTC time at the first waypoint, or None if the sheet has no date or no start time."""
    campaign: str = ""
    comments: list[str] = field(default_factory=list)
    """The Comments column, one entry per waypoint."""


@dataclass
class MovingLinesAnnotation:
    """A mark from a workbook's sheet of special points."""

    label: str
    kind: str
    """``drop_sonde``, ``free_form`` or ``polygon``."""
    points: list[tuple[float, float]]
    """One latitude and longitude, or a polygon's corners."""
    flight: str = ""
    """Name of the flight (sheet) it belongs to."""
    comment: str = ""
    minutes: float | None = None
    """Minutes after takeoff, or None if not known."""


def read_moving_lines_annotations(filepath: str | Path) -> list[MovingLinesAnnotation]:
    """Read the dropsondes, points and polygons marked in a workbook.

    Rows without a position are skipped.  A polygon's corners are rows of one
    flight named ``pg01_01``, ``pg01_02`` and so on; a corner without a label
    or a flight belongs with the row above it.

    Raises:
        HyPlanValueError: If a position cannot be read.
    """
    try:
        import openpyxl
    except ImportError as e:
        raise HyPlanRuntimeError(
            "Reading Moving Lines files needs openpyxl: pip install openpyxl") from e

    book = openpyxl.load_workbook(filepath, data_only=True)
    try:
        sheet = next((s for s in book.worksheets
                      if s.title.strip().lower() == _ANNOTATION_SHEET), None)
        rows = [] if sheet is None else list(sheet.iter_rows(min_row=2, values_only=True))
        epoch = book.epoch
    finally:
        book.close()
    found: list[MovingLinesAnnotation] = []
    areas: dict[tuple[str, str], MovingLinesAnnotation] = {}
    above: MovingLinesAnnotation | None = None  # the mark of the previous row
    for line, row in enumerate(rows, start=2):
        cells = [*row, *[None] * 9]
        spot = _position(cells[2], cells[3], f"{_ANNOTATION_SHEET} row {line}")
        if spot is None:
            continue
        label = "" if cells[0] is None else str(cells[0])
        kind = str(cells[1] or "free_form")
        days = _day_fraction(cells[5], epoch)
        if days is not None and days > 366:  # a date, not a time after takeoff
            days = None
        mark = MovingLinesAnnotation(
            label, kind, [spot], str(cells[4] or ""), str(cells[8] or ""),
            None if days is None else round(days * 86400) / 60.0)
        if kind == "polygon":  # its corners are rows named pg01_01, pg01_02, ...
            mark.label = label.rsplit("_", 1)[0]
            if (above and above.kind == kind and mark.flight.strip() in ("", above.flight)
                    and (not label.strip() or mark.label == above.label)):
                area = above
            elif label.strip():
                area = areas.setdefault((mark.flight, mark.label), mark)
            else:
                area = mark
            if area is not mark:
                area.points.append(spot)
                above = area
                continue
        found.append(mark)
        above = mark
    return found


def read_moving_lines(
    filepath: str | Path, *, use_speeds: bool = False,
) -> list[MovingLinesFlight]:
    """Read every flight in a Moving Lines workbook.

    Takes positions, altitudes, delays, names and the start time.  Distances
    and times are not read; ``compute_flight_plan`` works them out again.

    The workbook has no flight lines, only waypoints, so legs come back as
    transits.  Each waypoint's heading keeps the longer of its two legs
    straight, which puts turns on the short connectors between survey lines.

    Needs ``openpyxl``.  Save the workbook first if it is open in Excel.

    Args:
        filepath: The ``.xlsx`` file.
        use_speeds: Fly level legs at the speeds in the file, taken as true
            airspeed.  By default the aircraft model sets the speeds.

    Returns:
        One :class:`MovingLinesFlight` per sheet, in workbook order.  Sheets
        without waypoints are left out with a warning.

    Raises:
        HyPlanValueError: If the workbook has no flight sheets, none of them
            has a waypoint, or a row cannot be read.
    """
    try:
        import openpyxl
    except ImportError as e:
        raise HyPlanRuntimeError(
            "Reading Moving Lines files needs openpyxl: pip install openpyxl") from e

    book = openpyxl.load_workbook(filepath, data_only=True)
    try:
        sheets = [
            sheet for sheet in book.worksheets
            if sheet.title.strip().lower() != _ANNOTATION_SHEET
            and _header(sheet.cell(1, 1).value) == "wp"
            and _header(sheet.cell(1, 2).value).startswith("lat")
        ]
        flights = [
            flight for sheet in sheets
            if (flight := _read_sheet(sheet, use_speeds)) is not None]
    finally:
        book.close()
    if not sheets:
        raise HyPlanValueError(
            f"{filepath} has no Moving Lines flight sheets.  The '_for_pilots' "
            "files cannot be read; use the working file.")
    if not flights:
        raise HyPlanValueError(f"The flight sheets in {filepath} have no waypoints.")
    return flights


def _header(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).lower()


def _read_sheet(sheet: Any, use_speeds: bool) -> MovingLinesFlight | None:
    """The sheet's flight, or None with a warning if it has no waypoints."""
    rows = sheet.iter_rows(values_only=True)
    top = next(rows)
    columns = {_header(v): i for i, v in reversed(list(enumerate(top))) if v is not None}

    def cell(row: Sequence[Any], name: str) -> Any:
        i = columns.get(name)
        return row[i] if i is not None and i < len(row) else None

    def number(row: Sequence[Any], name: str, line: int) -> float | None:
        value = cell(row, name)
        if value is None or not str(value).strip():
            return None
        try:
            result = float(value)
        except (TypeError, ValueError):
            raise HyPlanValueError(
                f"{sheet.title!r} row {line}: cannot read {value!r} as {name}.") from None
        return result if math.isfinite(result) else None

    points: list[dict[str, Any]] = []
    for line, row in enumerate(rows, start=2):
        where = f"{sheet.title!r} row {line}"
        # Moving Lines also treats a row without a position as deleted.
        spot = _position(cell(row, "lat[+-90]"), cell(row, "lon[+-180]"), where)
        if spot is None:
            continue
        alt_m = number(row, "altitude[m]", line)
        alt_kft = number(row, "altitude[kft]", line)
        if alt_m is None:
            if alt_kft is not None:
                alt_m = alt_kft * 304.8
            elif points:
                alt_m = points[-1]["alt_m"]
                logger.warning("%s has no altitude; using the previous row's.", where)
            else:
                raise HyPlanValueError(f"{where} has no altitude.")
        elif alt_kft is not None and abs(alt_kft * 304.8 - alt_m) > 30.0:
            logger.warning(
                "%s: altitudes in meters and feet disagree; using meters.", where)
        if alt_m < 0.0:
            logger.warning("%s is below sea level; using 0 m.", where)
            alt_m = 0.0
        # Where both speeds are given Moving Lines goes by the knots column.
        speed = number(row, "speed[kt]", line)
        if speed is None and (mps := number(row, "speed[m/s]", line)) is not None:
            speed = (mps * ureg.meter / ureg.second).m_as(ureg.knot)
        points.append({
            "line": line,
            "lat": spot[0],
            "lon": spot[1],
            "alt_m": alt_m,
            "delay_min": number(row, "delayt[min]", line) or 0.0,
            "speed_kt": speed,
            "utc": cell(row, "utc[hh:mm]"),
            "name": str(cell(row, "wpnames") or "").strip() or f"WP{len(points) + 1}",
            "comment": str(cell(row, "comments") or "").strip(),
        })
    if not points:
        logger.warning("Skipping sheet %r, which has no waypoints.", sheet.title)
        return None

    headings = _headings([(p["lat"], p["lon"]) for p in points])
    waypoints = [
        Waypoint(
            p["lat"], p["lon"], heading, p["alt_m"] * ureg.meter,
            name=p["name"],
            delay=p["delay_min"] * ureg.minute if p["delay_min"] > 0 else None,
        )
        for p, heading in zip(points, headings, strict=True)
    ]
    if use_speeds:
        # A row's speed belongs to the leg arriving there.
        for here, a, b in zip(waypoints, points, points[1:], strict=False):
            if b["speed_kt"] and abs(a["alt_m"] - b["alt_m"]) < 1.0:
                here.speed = (b["speed_kt"] * ureg.knot).to("meter/second")

    date, campaign = _date_and_campaign(top)
    utc, epoch = points[0]["utc"], sheet.parent.epoch
    start = _day_fraction(utc, epoch)
    takeoff = None
    # Serial numbers in between are neither a start time nor a recent date.
    if start is None or not (0 <= start <= 366 or 20_000 < start < 100_000):
        if str(utc or "").strip():
            raise HyPlanValueError(
                f"{sheet.title!r} row {points[0]['line']}: cannot read {utc!r} as a UTC "
                "time.  Write it as hh:mm.")
    elif start > 366:  # the cell holds the date as well
        takeoff = datetime.datetime.combine(
            epoch, datetime.time(), tzinfo=datetime.timezone.utc,
        ) + datetime.timedelta(seconds=round(start * 86400))
    elif date is not None:
        takeoff = datetime.datetime.combine(
            date, datetime.time(), tzinfo=datetime.timezone.utc,
        ) + datetime.timedelta(seconds=round(start * 86400))
    return MovingLinesFlight(
        sheet.title, waypoints, takeoff, campaign, [p["comment"] for p in points])


def _position(lat: Any, lon: Any, where: str) -> tuple[float, float] | None:
    """Latitude and longitude from two cells, or None if either is blank."""
    if any(v is None or not str(v).strip() for v in (lat, lon)):
        return None
    latitude, longitude = _degrees(lat, where), _degrees(lon, where)
    if not -90.0 <= latitude <= 90.0:
        raise HyPlanValueError(f"{where}: latitude {lat!r} is not between -90 and 90.")
    if not -180.0 <= longitude <= 180.0:
        longitude = (longitude + 180.0) % 360.0 - 180.0
    return latitude, longitude


def _degrees(value: Any, where: str) -> float:
    """Decimal degrees from a number or text such as ``"22 58.783S"``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        pass
    else:
        if math.isfinite(number):
            return number
    match = re.fullmatch(
        r"\s*([-+]?\d+(?:\.\d+)?)[°\s]*(?:(\d+(?:\.\d+)?)['′\s]*)?"
        r"(?:(\d+(?:\.\d+)?)[\"″\s]*)?([NSEWnsew])?\s*", str(value))
    if match is None:
        raise HyPlanValueError(f"{where}: cannot read {value!r} as a coordinate.")
    degrees, minutes, seconds, side = match.groups()
    # Rounding can give 60, but not more.
    if float(minutes or 0) > 60 or float(seconds or 0) > 60:
        raise HyPlanValueError(f"{where}: {value!r} has more than 60 minutes or seconds.")
    size = abs(float(degrees)) + float(minutes or 0) / 60 + float(seconds or 0) / 3600
    negative = degrees.startswith("-") or (side or "").upper() in ("S", "W")
    return -size if negative else size


def _day_fraction(value: Any, epoch: datetime.datetime) -> float | None:
    """Days since midnight from a time cell, or None if it is not a time.

    A cell that holds a date as well gives the days since the workbook's *epoch*.
    """
    if isinstance(value, datetime.time):
        return (value.hour * 3600 + value.minute * 60 + value.second
                + value.microsecond / 1e6) / 86400
    if isinstance(value, datetime.timedelta):
        return value.total_seconds() / 86400
    if isinstance(value, datetime.datetime):
        from openpyxl.utils.datetime import to_excel
        return float(to_excel(value, epoch))
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    clock = re.fullmatch(r"\s*(\d+):([0-5]?\d)(?::([0-5]?\d))?\s*", str(value))
    if clock is not None:
        return (int(clock[1]) * 3600 + int(clock[2]) * 60 + int(clock[3] or 0)) / 86400
    return None


def _date_and_campaign(top: Sequence[Any]) -> tuple[datetime.date | None, str]:
    for i, value in enumerate(top):
        date: datetime.date | None = None
        if isinstance(value, datetime.datetime):
            date = value.date()
        elif isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
            try:
                date = datetime.date.fromisoformat(value.strip())
            except ValueError:
                continue
        if date is not None:
            campaign = top[i + 1] if i + 1 < len(top) else None
            return date, str(campaign or "").strip()
    return None, ""


def _headings(points: Sequence[tuple[float, float]]) -> list[float]:
    """Heading at each point that keeps the longer adjoining leg straight."""
    legs = [
        _GEOD.inv(a[1], a[0], b[1], b[0])
        for a, b in pairwise(points)
    ]
    headings: list[float] = []
    for i in range(len(points)):
        # Skip legs that go nowhere, such as a climb in place.
        before = next((leg for leg in reversed(legs[:i]) if leg[2] > 1.0), None)
        after = next((leg for leg in legs[i:] if leg[2] > 1.0), None)
        if after is not None and (before is None or after[2] >= before[2]):
            headings.append(after[0] % 360.0)
        elif before is not None:
            headings.append((before[1] + 180.0) % 360.0)
        else:
            headings.append(0.0)
    return headings


@dataclass
class MovingLinesPattern:
    """A saved pattern (``flt_module`` file) from Moving Lines."""

    name: str
    variables: dict[str, float | None]
    """Values the pattern asks for, with their defaults."""
    rows: list[tuple[str, str, str, str, int]]
    """Bearing, distance or time, altitude, name, and the point to measure from."""
    notes: str = ""

    @property
    def uses_time(self) -> bool:
        """Whether some legs are given by their flying time."""
        return any("time" in row[1].lower() for row in self.rows)

    def waypoints(
        self,
        start: Waypoint,
        values: dict[str, float] | None = None,
        *,
        sun_azimuth: float = 0.0,
        speed_kt: float | None = None,
        metric_distance: bool = True,
        metric_altitude: bool = False,
    ) -> list[Waypoint]:
        """The pattern's points, starting from *start*, which is not included.

        Args:
            start: The point before the pattern.  Needs an altitude.
            values: Values for ``variables``.  Upper and lower case are the same.
            sun_azimuth: The direction of the sun, for patterns that use it
                (``azi`` or ``PP``).
            speed_kt: Ground speed, for legs given by their flying time.
            metric_distance: Distances in the file are km, not nmi.
            metric_altitude: Altitudes in the file are meters, not feet.

        Raises:
            HyPlanValueError: If a value is missing or is not one of
                ``variables``, or the pattern cannot be worked out.
        """
        from .script import evaluate

        known = {"azi": sun_azimuth, "pp": sun_azimuth}
        given = {name.lower(): value for name, value in (values or {}).items()}
        for name in given.keys() - {name.lower() for name in self.variables}:
            if name in known:
                raise HyPlanValueError(
                    f"{self.name}: give the direction of the sun as sun_azimuth, not {name}.")
            raise HyPlanValueError(
                f"{self.name} has no variable {name}.  "
                f"It has: {', '.join(self.variables) or 'none'}.")
        for name, default in self.variables.items():
            value = given.get(name.lower(), default)
            if value is None:
                raise HyPlanValueError(f"{self.name}: give a value for {name}.")
            known[name.lower()] = float(value)

        def number(text: str) -> float:
            def look_up(name: str) -> float:
                if name.lower() not in known:
                    raise HyPlanValueError(f"{self.name}: {name!r} is not defined.")
                return known[name.lower()]

            result = evaluate(text, look_up)
            if isinstance(result, tuple):
                raise HyPlanValueError(f"{self.name}: {text!r} is not a number.")
            return result

        if start.altitude_msl is None:
            raise HyPlanValueError("The starting point needs an altitude.")
        points = [start]
        altitude = start.altitude_msl
        for bearing, length, height, name, origin in self.rows:
            if not -1 <= origin < len(points):
                raise HyPlanValueError(f"{self.name}: there is no point {origin} yet.")
            unit = 1000.0 if metric_distance else 1852.0
            if "time" in length.lower():
                if speed_kt is None:
                    raise HyPlanValueError(f"{self.name} needs a speed.")
                unit = speed_kt * 1852.0 / 60.0
            if height:
                altitude = number(height) * (ureg.meter if metric_altitude else ureg.foot)
            lon, lat, _ = _GEOD.fwd(
                points[origin].longitude, points[origin].latitude,
                number(bearing), number(length) * unit)
            points.append(Waypoint(lat, lon, 0.0, altitude, name=name or None))
        for point, heading in zip(
                points, _headings([(p.latitude, p.longitude) for p in points]), strict=True):
            if point is not start:
                point.heading = heading
        return points[1:]


def read_moving_lines_pattern(
    filepath: str | Path, text: str | None = None,
) -> MovingLinesPattern:
    """Read a Moving Lines ``flt_module`` file.

    Args:
        filepath: The ``.flt`` file.
        text: Its contents, if already read.

    Raises:
        HyPlanValueError: If it is not such a file.
    """
    if text is None:
        text = Path(filepath).read_text(encoding="utf-8", errors="replace")
    text = text.removeprefix("\ufeff")  # the byte order mark some editors add
    name = Path(filepath).stem
    variables: dict[str, float | None] = {}
    rows, notes, asked = [], [], False
    for line in (raw.strip() for raw in text.splitlines()):
        if line.startswith("#"):
            notes.append(line.lstrip("# "))
        elif line.startswith("%"):
            if asked:
                continue
            asked = True
            for part in line.lstrip("% ").split(","):
                key, _, default = (p.strip() for p in part.partition("="))
                if re.fullmatch(r"[A-Za-z_]\w*", key) and key.lower() not in ("azi", "pp"):
                    try:
                        variables[key] = float(default) if default else None
                    except ValueError:
                        variables[key] = None
        elif line:
            origin = re.search(r"@(\d+)(?=,|$)", line.replace(" ", ""))
            cells = [c.strip() for c in re.sub(r"\s*@\s*\d+", "", line).split(",")]
            if not 2 <= len(cells) <= 4 or not cells[0] or not cells[1]:
                raise HyPlanValueError(f"{filepath} is not a Moving Lines pattern: {line!r}")
            cells += [""] * (4 - len(cells))
            rows.append((cells[0], cells[1], cells[2], cells[3],
                         int(origin.group(1)) if origin else -1))
    if not rows:
        raise HyPlanValueError(f"{filepath} is not a Moving Lines pattern.")
    return MovingLinesPattern(name, variables, rows, "\n".join(notes))
