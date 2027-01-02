"""Time-optimized coverage of an area with parallel flight lines.

:func:`optimize_flight_box` chooses the flight direction that covers an area
in the least flight time.  The generators in :mod:`hyplan.flight_box` lay out
lines for one direction; this module compares many, using the optimizer's
flight-time model.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from typing import Any

import pandas as pd
import pyproj
import shapely
from pint import Quantity
from shapely.affinity import rotate
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry

from ._route_search import _require_ortools
from .aircraft import Aircraft
from .airports import Airport
from .exceptions import HyPlanRuntimeError, HyPlanValueError
from .flight_line import FlightLine
from .flight_optimizer import _CostModel, _LegEnd, greedy_optimize, optimize_route
from .geometry import (
    minimum_rotated_rectangle,
    rectangle_dimensions,
    transform_geometry,
)
from .instruments import ScanningSensor
from .units import altitude_to_flight_level, ureg

logger = logging.getLogger(__name__)

__all__ = ["FlightBoxResult", "optimize_flight_box"]

# One straight pass: (offset across track, start, end) in meters, in a frame
# whose x axis points along the flight direction.
_Pass = tuple[float, float, float]

_MIN_SEPARATION_DEG = 2.0  # between directions scheduled in full

_COST_MODEL_ARGS = (
    "start_offset", "end_offset", "wind_speed", "wind_direction", "wind_source", "takeoff_time",
)


@dataclass
class FlightBoxResult:
    """Result of :func:`optimize_flight_box`.

    Attributes:
        lines: Flight lines for the best direction, in position order.
        azimuth: Their direction in degrees from true north, 0 to 180.
        schedule: The optimizer's result for those lines.  Pass it to
            :func:`~hyplan.flight_optimizer.plan_sorties`.
        candidates: One row per direction tried, fastest first.
            ``estimated_hours`` is a quick estimate of time on lines and in
            turns; ``scheduled_hours`` is the full flight time from takeoff to
            landing, and is only filled in for the directions scheduled.
    """

    lines: list[FlightLine]
    azimuth: float
    schedule: dict[str, Any]
    candidates: pd.DataFrame


def optimize_flight_box(
    aircraft: Aircraft,
    instrument: ScanningSensor,
    altitude_msl: Quantity,
    area: Polygon | MultiPolygon,
    takeoff_airport: Airport,
    *,
    airports: Iterable[Airport] = (),
    ground_elevation: Quantity = ureg.Quantity(0, "meter"),
    overlap: float = 20,
    end_margin: Quantity = ureg.Quantity(1, "kilometer"),
    azimuths: Iterable[float] | None = None,
    azimuth_step: float = 5,
    n_schedule: int = 3,
    box_name: str = "Line",
    optimizer: Callable[..., dict[str, Any]] | None = None,
    **optimizer_kwargs: Any,
) -> FlightBoxResult:
    """Cover an area with parallel flight lines in the least flight time.

    Lays out lines in many directions, estimates the flight time of each
    layout, and schedules the most promising ones with the route optimizer,
    including turns, wind, transit and refueling.  The direction
    :func:`~hyplan.flight_box.box_around_polygon` would choose is always
    scheduled too.

    Each line is only as long as it needs to be to image its share of the area
    (out to halfway to the next line), and lines that aren't needed are left
    out.  A gap in the area, such as a bay or a hole, splits a line in two when
    flying across would take longer than a turn.

    Assumes flat ground at ``ground_elevation``.  Over terrain above that, the
    swath narrows and overlap is lost, so use the highest ground in the area to
    guarantee coverage.  Terrain clearance is not checked.

    Args:
        aircraft: Aircraft performing the survey.
        instrument: Sensor with a swath centered on the flight track.
        altitude_msl: Flight altitude above mean sea level.
        area: Area to cover (WGS84 lon/lat).  May be concave, have holes, or
            be in several parts.
        takeoff_airport: Departure airport.
        airports: Airports available for refueling.
        ground_elevation: Ground elevation used to compute the swath width.
        overlap: Overlap between adjacent swaths, in percent.
        end_margin: Extra length added to both ends of every line.
        azimuths: Flight directions to consider, in degrees from true north,
            for example to avoid sun glint.  Lines may be flown either way.  By
            default, every ``azimuth_step`` degrees plus the directions
            parallel to the sides of the area's convex hull.
        azimuth_step: Spacing of the default directions, in degrees.
        n_schedule: Number of directions to schedule in full.  More is slower
            but less likely to miss the best one.  Many lines with wind can take
            a minute or more.
        box_name: Prefix for flight line names.
        optimizer: Function that schedules the lines.  By default,
            :func:`~hyplan.flight_optimizer.optimize_route` if OR-Tools is
            installed, otherwise
            :func:`~hyplan.flight_optimizer.greedy_optimize`.  Greedy is
            several times faster, and nearly as good if no refueling is needed.
        **optimizer_kwargs: Other arguments for the optimizer, such as
            ``return_airport``, ``max_endurance`` or ``wind_source``.
            ``time_limit`` (seconds, default 5) applies to each direction
            scheduled.

    Returns:
        A :class:`FlightBoxResult`.

    Raises:
        HyPlanValueError: For invalid inputs, or a sensor whose swath is not
            centered on the track (such as a side-looking radar).
    """
    if not isinstance(area, (Polygon, MultiPolygon)) or area.is_empty or not area.is_valid:
        raise HyPlanValueError("area must be a valid, non-empty Polygon or MultiPolygon.")
    if not 0 <= overlap < 100:
        raise HyPlanValueError("overlap must be at least 0 and less than 100.")
    if azimuth_step <= 0 or n_schedule < 1:
        raise HyPlanValueError("azimuth_step must be positive and n_schedule at least 1.")
    port, starboard = instrument.swath_offset_angles()
    if not math.isclose(port, -starboard, abs_tol=1e-6):
        raise HyPlanValueError("optimize_flight_box needs a sensor whose swath is centered on the track.")
    height = altitude_msl - ground_elevation
    if height.magnitude <= 0:
        raise HyPlanValueError("altitude_msl must be above ground_elevation.")
    margin_m = end_margin.m_as(ureg.meter)
    if margin_m < 0:
        raise HyPlanValueError("end_margin must not be negative.")

    if optimizer is None:
        optimizer = _default_optimizer(optimizer_kwargs)

    swath_m = float(instrument.swath_width(height).m_as(ureg.meter))
    spacing_m = swath_m * (1 - overlap / 100)
    area = shapely.force_2d(area)
    to_local, to_lonlat = _local_projection(area)
    local_area = transform_geometry(to_local, area)

    default = rectangle_dimensions(minimum_rotated_rectangle(area.convex_hull))[2] % 180
    if azimuths is None:
        directions = [default, *_hull_directions(local_area)]
        directions += [i * azimuth_step for i in range(math.ceil(180 / azimuth_step))]
    else:
        directions = [float(a) % 180 for a in azimuths]
        if not directions:
            raise HyPlanValueError("azimuths must not be empty.")
    # Directions within 0.1 degree of each other are the same.
    directions = list({round(a, 1) % 180: a for a in reversed(directions)}.values())

    costs = _CostModel(
        aircraft, **{k: v for k, v in optimizer_kwargs.items() if k in _COST_MODEL_ARGS})

    def to_line(passed: _Pass, azimuth: float, name: str) -> FlightLine:
        offset, start, end = passed
        track = rotate(
            shapely.LineString([(start, offset), (end, offset)]), 90 - azimuth, origin=(0, 0))
        (lon1, lat1), (lon2, lat2) = transform_geometry(to_lonlat, track).coords
        return FlightLine.from_endpoints(
            lat1, lon1, lat2, lon2, altitude_msl=altitude_msl, site_name=name)

    rows = []
    layouts = {}
    for azimuth in directions:
        speed, turn_h = _speed_and_turn(
            costs, partial(to_line, azimuth=azimuth, name="probe"), spacing_m)
        passes = _lay_out(
            local_area, azimuth, swath_m, spacing_m, margin_m, max_gap_m=speed * turn_h)
        layouts[azimuth] = passes
        length_m = sum(end - start for _offset, start, end in passes)
        rows.append({
            "azimuth": azimuth,
            "n_lines": len(passes),
            "line_km": length_m / 1000,
            "estimated_hours": length_m / speed + turn_h * (len(passes) - 1),
        })
    table = pd.DataFrame(rows).sort_values("estimated_hours", ignore_index=True)

    chosen: list[float] = []
    for azimuth in table["azimuth"]:
        # Nearly equal directions give nearly equal schedules; try others.
        if all(abs((azimuth - c + 90) % 180 - 90) >= _MIN_SEPARATION_DEG for c in chosen):
            chosen.append(azimuth)
        if len(chosen) == n_schedule:
            break
    if default in layouts and default not in chosen:
        chosen.append(default)
    level = altitude_to_flight_level(altitude_msl)
    results = {}
    for azimuth in chosen:
        names = _pass_names(layouts[azimuth])
        lines = [
            to_line(passed, azimuth, f"{box_name}_L{name}_{level}")
            for passed, name in zip(layouts[azimuth], names, strict=True)
        ]
        schedule = optimizer(
            aircraft, lines, list(airports), takeoff_airport, **optimizer_kwargs)
        results[azimuth] = (lines, schedule)
        logger.info(
            f"Azimuth {azimuth:.1f}: {len(lines)} lines, {schedule['total_time']:.2f} h, "
            f"{len(schedule['items_skipped'])} skipped")

    def missed_km(azimuth: float) -> float:
        lines, schedule = results[azimuth]
        skipped = set(schedule["items_skipped"])
        return sum(line.length.m_as(ureg.kilometer) for line in lines if line.site_name in skipped)

    for column, value in (
        ("scheduled_hours", lambda a: results[a][1]["total_time"]),
        ("days", lambda a: results[a][1]["days_used"]),
        ("skipped_km", missed_km),
    ):
        table[column] = [value(a) if a in results else math.nan for a in table["azimuth"]]
    table = table.sort_values(
        ["skipped_km", "scheduled_hours", "estimated_hours"], ignore_index=True)
    best = float(table["azimuth"][0])
    lines, schedule = results[best]
    return FlightBoxResult(lines, best, schedule, table)


def _default_optimizer(optimizer_kwargs: dict[str, Any]) -> Callable[..., dict[str, Any]]:
    """``optimize_route`` if OR-Tools is installed, otherwise ``greedy_optimize``.

    Removes arguments that only ``optimize_route`` accepts when falling back.
    """
    try:
        _require_ortools()
    except HyPlanRuntimeError:
        logger.info(
            "OR-Tools is not installed; using greedy_optimize. "
            "For shorter schedules: pip install hyplan[routing]")
        ignored = [k for k in ("time_limit", "minimize") if optimizer_kwargs.pop(k, None) is not None]
        if ignored:
            logger.warning(f"Ignored without OR-Tools: {', '.join(ignored)}.")
        return greedy_optimize
    return optimize_route


def _local_projection(area: BaseGeometry) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Transforms to and from meters east and north of the area's center."""
    center = area.centroid
    local = pyproj.CRS.from_proj4(
        f"+proj=aeqd +lat_0={center.y} +lon_0={center.x} +datum=WGS84 +units=m")
    return (
        pyproj.Transformer.from_crs("EPSG:4326", local, always_xy=True).transform,
        pyproj.Transformer.from_crs(local, "EPSG:4326", always_xy=True).transform,
    )


def _hull_directions(local_area: BaseGeometry) -> list[float]:
    """Directions parallel to the sides of the convex hull.

    A convex area is narrowest across one of these, so that one needs the
    fewest lines.
    """
    # Simplifying keeps a detailed coastline from giving hundreds of sides.
    extent = math.hypot(*(b - a for a, b in zip(
        local_area.bounds[:2], local_area.bounds[2:], strict=True)))
    hull = local_area.convex_hull.simplify(0.01 * extent)
    points = list(hull.exterior.coords)
    return [
        math.degrees(math.atan2(x2 - x1, y2 - y1)) % 180
        for (x1, y1), (x2, y2) in itertools.pairwise(points)
    ]


def _speed_and_turn(
    costs: _CostModel, to_line: Callable[[_Pass], FlightLine], spacing_m: float,
) -> tuple[float, float]:
    """Mean speed along lines (m/h), and hours from the end of one to the next.

    Turning onto an adjacent line can take longer than onto one further away,
    which the optimizer exploits by skipping lines, so the quickest of several
    spacings is used.
    """
    length_m = 50_000.0
    line = to_line((0.0, 0.0, length_m))
    with_ends_m = costs.extended(line).length.m_as(ureg.meter)
    hours = (costs.internal(line) + costs.internal(line.reverse())) / 2
    speed = with_ends_m / hours

    def turn(flown: FlightLine, following: FlightLine) -> float:
        return costs.transit(
            _LegEnd(costs.extended(flown).waypoint2, False),
            _LegEnd(costs.extended(following).waypoint1, False))

    turns = []
    for skip in (1, 2, 3, 4):
        other = to_line((skip * spacing_m, 0.0, length_m))
        turns.append((turn(line, other.reverse()) + turn(other.reverse(), line)) / 2)
    return speed, min(turns) + (with_ends_m - length_m) / speed


def _lay_out(
    local_area: BaseGeometry, azimuth: float, swath_m: float, spacing_m: float,
    margin_m: float, max_gap_m: float,
) -> list[_Pass]:
    """Fewest evenly spaced passes that image the whole area."""
    turned = rotate(local_area, azimuth - 90, origin=(0, 0))
    left, bottom, right, top = turned.bounds
    width = top - bottom
    n = max(1, math.ceil((width - swath_m) / spacing_m - 1e-9) + 1)
    first = (bottom + top) / 2 - (n - 1) * spacing_m / 2

    passes = []
    for k in range(n):
        offset = first + k * spacing_m
        # Each pass images the strip halfway to its neighbors; the outermost
        # ones reach the edge of the area, which is within their swath.
        low = bottom - 1 if k == 0 else offset - spacing_m / 2
        high = top + 1 if k == n - 1 else offset + spacing_m / 2
        strip = turned.intersection(box(left - 1, low, right + 1, high))
        spans = sorted(
            (part.bounds[0] - margin_m, part.bounds[2] + margin_m)
            for part in shapely.get_parts(strip) if part.area > 0
        )
        merged: list[list[float]] = []
        for start, end in spans:
            if merged and start - merged[-1][1] <= max_gap_m:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        passes += [(offset, start, end) for start, end in merged]
    return passes


def _pass_names(passes: list[_Pass]) -> list[str]:
    """Number passes by position; pieces of a split line are "03-1", "03-2"."""
    offsets = [offset for offset, _start, _end in passes]
    names = []
    number = {offset: i for i, offset in enumerate(dict.fromkeys(offsets), 1)}
    seen: dict[float, int] = {}
    for offset in offsets:
        seen[offset] = seen.get(offset, 0) + 1
        piece = f"-{seen[offset]}" if offsets.count(offset) > 1 else ""
        names.append(f"{number[offset]:02d}{piece}")
    return names
