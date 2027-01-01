"""Segment record builders and flight-phase classification."""

from __future__ import annotations

import datetime
import itertools
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import pymap3d.vincenty
from pint import Quantity
from pyproj import Geod

from ..aircraft import Aircraft
from ..airports import Airport
from ..exceptions import HyPlanValueError
from ..flight_line import FlightLine
from ..geometry import geodesic_midpoint
from ..units import ureg
from ..waypoint import Waypoint
from ..winds.utils import (
    _resolve_wind_factor,
    _resolve_wind_uv,
    _track_hold_solution_from_uv,
)

if TYPE_CHECKING:
    from shapely.geometry import LineString

    from ..winds import WindField

logger = logging.getLogger(__name__)


def _bearing_between(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial great-circle bearing in degrees from point 1 to point 2."""
    _, az = pymap3d.vincenty.vdist(lat1, lon1, lat2, lon2)
    return float(az)


def _direct_segment_record(
    start_wp: Waypoint,
    end_wp: Waypoint,
    aircraft: Aircraft,
    segment_type: str,
    wind_speed: Quantity | None = None,
    wind_direction: float | None = None,
    wind_source: WindField | None = None,
    segment_time: datetime.datetime | None = None,
) -> dict[str, Any]:
    """Create a direct great-circle segment between two pattern waypoints.

    Used for densely-spaced pattern waypoints (spiral, polygon, etc.) where
    a Dubins path would distort the intended geometry.
    """
    from shapely.geometry import LineString as _LineString

    geom = _LineString([
        (start_wp.longitude, start_wp.latitude),
        (end_wp.longitude, end_wp.latitude),
    ])

    # Distance via Vincenty (metres)
    dist_m, _ = pymap3d.vincenty.vdist(
        start_wp.latitude, start_wp.longitude,
        end_wp.latitude, end_wp.longitude,
    )
    dist_m = float(dist_m)
    dist_nm = ureg.Quantity(dist_m, "meter").m_as(ureg.nautical_mile)

    # Average altitude for speed lookup
    alt_start = start_wp.altitude_msl or ureg.Quantity(0, "foot")
    alt_end = end_wp.altitude_msl or ureg.Quantity(0, "foot")
    avg_alt = (alt_start + alt_end) / 2.0
    speed = start_wp.speed if start_wp.speed is not None else aircraft.cruise_speed_at(avg_alt)
    heading = _bearing_between(
        start_wp.latitude, start_wp.longitude, end_wp.latitude, end_wp.longitude,
    )
    mid_lat, mid_lon = geodesic_midpoint(
        start_wp.latitude, start_wp.longitude,
        end_wp.latitude, end_wp.longitude,
    )
    factor = _resolve_wind_factor(
        speed, heading,
        mid_lat, mid_lon, avg_alt, segment_time,
        wind_source, wind_speed, wind_direction,
    )
    time_min = (ureg.Quantity(dist_m, "meter") / speed).m_as(ureg.minute) * factor

    return {
        "geometry": geom,
        "start_lat": start_wp.latitude,
        "start_lon": start_wp.longitude,
        "end_lat": end_wp.latitude,
        "end_lon": end_wp.longitude,
        "start_altitude": alt_start.m_as(ureg.foot),
        "end_altitude": alt_end.m_as(ureg.foot),
        "start_heading": start_wp.heading,
        "end_heading": end_wp.heading,
        "time_to_segment": time_min,
        "segment_type": segment_type,
        "segment_name": f"{start_wp.name or 'WP'} to {end_wp.name or 'WP'}",
        "distance": dist_nm,
    }


_GRAVITY_MS2 = 9.80665

_GEOD = Geod(ellps="WGS84")

# Waypoint.segment_type values for legs that are flown exactly as laid out,
# with no Dubins path, and the segment type each one gets in the plan.
LAID_OUT_LEGS = {
    "cruise_climb": "cruise_climb",
    "level_leg": "transit",
    "takeoff_leg": "takeoff",
    "climb_leg": "climb",
    "descent_leg": "descent",
    "turn_arc": "turn",
}


def arc_end(
    lat: float, lon: float, heading: float, radius_m: float, turn_deg: float,
) -> tuple[float, float]:
    """Point reached after turning *turn_deg* (positive = right) from *heading*."""
    half = turn_deg / 2.0
    chord = 2.0 * radius_m * np.sin(np.radians(abs(half)))
    end_lon, end_lat, _ = _GEOD.fwd(lon, lat, heading + half, chord)
    return float(end_lat), float(end_lon)


def _arc_through(start_wp: Waypoint, end_wp: Waypoint) -> tuple[float, float]:
    """Radius (m) and signed angle (deg) of the arc leaving *start_wp* on its heading."""
    bearing, _, chord = _GEOD.inv(
        start_wp.longitude, start_wp.latitude, end_wp.longitude, end_wp.latitude)
    half = (bearing - start_wp.heading + 180.0) % 360.0 - 180.0
    if abs(half) < 1e-6 or chord <= 0:
        raise HyPlanValueError("A turn_arc leg must end to one side of its start heading.")
    return chord / (2.0 * np.sin(np.radians(abs(half)))), 2.0 * half


def _least_climb_minutes(
    aircraft: Aircraft, start: Quantity, end: Quantity, length_m: float, tailwind: Quantity,
    minutes: float,
) -> float:
    """Shortest time for a cruise climb; warns if the leg is too short for it.

    *minutes* is how long the leg takes at cruise speed.
    """
    if end > start:
        # Plan validation reports legs above the ceiling.
        time, distance = aircraft._climb(
            start, end, wind_along_track=tailwind, _allow_above_ceiling=True)
    else:
        time, distance = aircraft._descend(start, end, wind_along_track=tailwind)
    # Allow a few percent, and small steps in a track being followed.
    small = abs((end - start).m_as(ureg.foot)) <= 100.0
    if not small and length_m < 0.95 * distance.m_as(ureg.meter) \
            and minutes < 0.95 * time.m_as(ureg.minute):
        logger.warning(
            f"A cruise_climb leg from {start.m_as(ureg.foot):,.0f} to "
            f"{end.m_as(ureg.foot):,.0f} ft needs about "
            f"{distance.m_as(ureg.nautical_mile):.1f} nmi, but is only "
            f"{length_m / 1852.0:.1f} nmi long. Make the leg longer or the "
            "altitude change smaller.")
    return float(time.m_as(ureg.minute))


def _laid_out_record(
    start_wp: Waypoint,
    end_wp: Waypoint,
    aircraft: Aircraft,
    *,
    wind_speed: Quantity | None = None,
    wind_direction: float | None = None,
    wind_source: WindField | None = None,
    segment_time: datetime.datetime | None = None,
) -> dict[str, Any]:
    """Record for a leg flown exactly along its given track (see LAID_OUT_LEGS).

    The aircraft holds the ground track, so wind changes the time and heading
    but not the path.  Climb and descent legs take the time the aircraft's
    climb or descent profile gives, and a cruise climb takes at least that.
    A cruise climb too steep for the aircraft logs a warning.
    """
    from shapely.geometry import LineString as _LineString

    if start_wp.altitude_msl is None or end_wp.altitude_msl is None:
        raise HyPlanValueError(
            f"A {start_wp.segment_type} leg needs an altitude at both ends.")
    leg = start_wp.segment_type
    assert leg is not None
    lat0, lon0 = start_wp.latitude, start_wp.longitude
    lat1, lon1 = end_wp.latitude, end_wp.longitude
    if leg == "turn_arc":
        radius, turn = _arc_through(start_wp, end_wp)
        length = radius * np.radians(abs(turn))
        n = max(2, int(np.ceil(abs(turn) / 5.0)) + 1)
        points = [arc_end(lat0, lon0, start_wp.heading, radius, turn * f)
                  for f in np.linspace(0.0, 1.0, n)]
        tracks = start_wp.heading + turn * (np.arange(n - 1) + 0.5) / (n - 1)
        end_track = (start_wp.heading + turn) % 360.0
        start_track = start_wp.heading
    else:
        start_track, back, length = _GEOD.inv(lon0, lat0, lon1, lat1)
        end_track = (back + 180.0) % 360.0
        n = max(2, int(length / 50_000.0) + 2)
        mids = _GEOD.npts(lon0, lat0, lon1, lat1, n - 2) if n > 2 else []
        points = [(lat0, lon0), *((lat, lon) for lon, lat in mids), (lat1, lon1)]
        tracks = np.array([
            _GEOD.inv(a[1], a[0], b[1], b[0])[0] if a != b else start_track
            for a, b in itertools.pairwise(points)
        ])
    points[-1] = (lat1, lon1)

    mid_lat, mid_lon = geodesic_midpoint(lat0, lon0, lat1, lon1) \
        if length > 0 else (lat0, lon0)
    mid_alt = (start_wp.altitude_msl + end_wp.altitude_msl) / 2.0
    uv = _resolve_wind_uv(
        mid_lat, mid_lon, mid_alt, segment_time,
        wind_source, wind_speed, wind_direction) or (0.0, 0.0)
    u, v = (ureg.Quantity(w, "meter/second") for w in uv)

    alts = np.linspace(
        start_wp.altitude_msl.m_as(ureg.meter), end_wp.altitude_msl.m_as(ureg.meter), n)
    seconds = 0.0
    solutions = []
    for track, alt in zip(tracks, (alts[:-1] + alts[1:]) / 2.0, strict=True):
        tas = start_wp.speed if start_wp.speed is not None \
            else aircraft.cruise_speed_at(ureg.Quantity(alt, "meter"))
        solution = _track_hold_solution_from_uv(tas, float(track), u, v)
        solutions.append(solution)
        seconds += length / (n - 1) / solution["groundspeed"].m_as("meter/second")
    minutes = seconds / 60.0
    if leg in ("takeoff_leg", "climb_leg", "descent_leg"):
        solve = aircraft._descend if leg == "descent_leg" else aircraft._climb
        minutes = solve(start_wp.altitude_msl, end_wp.altitude_msl)[0].m_as(ureg.minute)
    alt_change = (end_wp.altitude_msl - start_wp.altitude_msl).m_as(ureg.foot)
    if leg == "cruise_climb" and abs(alt_change) > 1.0:
        minutes = max(minutes, _least_climb_minutes(
            aircraft, start_wp.altitude_msl, end_wp.altitude_msl, length,
            solutions[len(solutions) // 2]["alongtrack_wind"], minutes))

    record = {
        "geometry": _LineString([(lon, lat) for lat, lon in points]),
        "start_lat": lat0, "start_lon": lon0,
        "end_lat": lat1, "end_lon": lon1,
        "start_altitude": start_wp.altitude_msl.m_as(ureg.foot),
        "end_altitude": end_wp.altitude_msl.m_as(ureg.foot),
        "start_heading": solutions[0]["heading_deg"] if leg != "turn_arc" else start_track,
        "end_heading": solutions[-1]["heading_deg"] if leg != "turn_arc" else end_track,
        "time_to_segment": minutes,
        "segment_type": LAID_OUT_LEGS[leg],
        "segment_name": f"{start_wp.name or 'WP'} to {end_wp.name or 'WP'}",
        "distance": length / 1852.0,
    }
    if leg == "turn_arc" and abs(alt_change) > 1.0:
        record["segment_type"] = "climb" if alt_change > 0 else "descent"
    if leg != "turn_arc" and minutes > 0:
        middle = solutions[len(solutions) // 2]
        record["tailwind_kts"] = middle["alongtrack_wind"].m_as(ureg.knot)
        record["crosswind_kts"] = middle["crosstrack_wind"].m_as(ureg.knot)
        record["groundspeed_kts"] = record["distance"] / minutes * 60.0
    return record


_PHASE_SPEED_GETTER = {
    "climb":   "climb_speed_at",
    "cruise":  "cruise_speed_at",
    "descent": "descent_speed_at",
}


def loiter_orbit_geometry(
    waypoint: Waypoint,
    aircraft: Aircraft,
    n_points: int = 72,
    *,
    phase: str = "cruise",
) -> LineString:
    """Closed ground-track polygon for a Waypoint loiter (right-hand orbit).

    Computes the turn radius from the aircraft's per-phase bank angle
    and the corresponding TAS schedule at the waypoint's altitude:

        r = v² / (g · tan(φ_phase))

    The orbit center is placed perpendicular to the waypoint's heading
    on the right side (FAA-standard right-hand hold), so the waypoint
    sits on the orbit. The returned ring traces a single full revolution
    sampled at ``n_points`` evenly spaced bearings.

    **Used by** the spiral-up / spiral-down branches of
    :meth:`Aircraft._hybrid_path`: when the integrated climb (or
    descent) horizontal distance exceeds the leg length, the aircraft
    can't reach cruise altitude along the leg and instead flies an
    orbit at the start (or end) waypoint while gaining (or losing)
    altitude.  In that case the caller passes ``phase="climb"`` (or
    ``"descent"``) and ``waypoint.altitude_msl`` set to the midpoint
    altitude of the climb (resp. descent).  Also available for
    explicit loiter / hold modeling.

    Args:
        waypoint: Loiter waypoint. ``altitude_msl`` and ``heading`` are
            both required.
        aircraft: Aircraft model.  Bank comes from
            ``turn_model.bank_by_phase.for_phase(phase)``; TAS from the
            phase-specific speed schedule (``climb_speed_at``,
            ``cruise_speed_at``, ``descent_speed_at``).
        n_points: Sample resolution around the orbit (default 72 → 5° spacing).
        phase: Which entry of :class:`PhaseBankAngles` (and the
            matching speed schedule) drives the radius.  Use
            ``"climb"`` for spiral-up holds at departure, ``"cruise"``
            for in-survey loiters (default), ``"descent"`` for
            spiral-down holds at arrival.

    Returns:
        :class:`shapely.geometry.LineString` of (lon, lat) coordinates,
        closed (first point == last point), in WGS84.

    Raises:
        ValueError: If ``waypoint.altitude_msl`` is missing or
            ``phase`` isn't one of ``"climb"`` / ``"cruise"`` /
            ``"descent"``.
    """
    from shapely.geometry import LineString

    from ..geometry import get_utm_transforms, transform_geometry

    if waypoint.altitude_msl is None:
        raise ValueError(
            "loiter_orbit_geometry requires waypoint.altitude_msl to be set."
        )

    speed_attr = _PHASE_SPEED_GETTER.get(phase)
    if speed_attr is None:
        raise ValueError(
            f"Unknown loiter phase {phase!r}; "
            "expected 'climb', 'cruise', or 'descent'."
        )

    speed_mps = (
        getattr(aircraft, speed_attr)(waypoint.altitude_msl)
        .m_as("meter/second")
    )
    bank_deg = aircraft.turn_model.bank_by_phase.for_phase(phase)
    bank_rad = np.radians(bank_deg)
    radius_m = (speed_mps ** 2) / (_GRAVITY_MS2 * np.tan(bank_rad))

    # Project the waypoint to UTM and offset perpendicular-right of the heading
    # to find the orbit center.
    from shapely.geometry import Point
    wp_pt = Point(waypoint.longitude, waypoint.latitude)
    to_utm, from_utm = get_utm_transforms([wp_pt])
    wp_utm = transform_geometry(to_utm, wp_pt)
    perp_az_rad = np.radians(waypoint.heading + 90.0)
    cx = wp_utm.x + radius_m * np.sin(perp_az_rad)
    cy = wp_utm.y + radius_m * np.cos(perp_az_rad)

    # Closed orbit ring: first sample lies at the waypoint itself.
    angles = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    angles = np.concatenate([angles, angles[:1]])
    start_angle = np.arctan2(wp_utm.y - cy, wp_utm.x - cx)
    # Right-hand hold goes clockwise viewed from above → angle decreases.
    sample_angles = start_angle - angles
    xs = cx + radius_m * np.cos(sample_angles)
    ys = cy + radius_m * np.sin(sample_angles)

    pts_utm = [Point(x, y) for x, y in zip(xs, ys, strict=False)]
    pts_wgs = [transform_geometry(from_utm, p) for p in pts_utm]
    return LineString([(p.x, p.y) for p in pts_wgs])


def create_flight_line_record(flight_line: FlightLine, aircraft: Aircraft) -> dict[str, Any]:
    """
    Create a flight line record dictionary for inclusion in a flight plan DataFrame.

    Args:
        flight_line (FlightLine): The flight line to convert.
        aircraft (Aircraft): Aircraft used to compute segment timing.

    Returns:
        dict: Record with geometry, endpoints, altitudes (feet MSL), headings,
            time (minutes), segment type, and distance (nautical miles).
    """
    return {
        "geometry": flight_line.geometry,
        "start_lat": flight_line.lat1,
        "start_lon": flight_line.lon1,
        "end_lat": flight_line.lat2,
        "end_lon": flight_line.lon2,
        "start_altitude": flight_line.altitude_msl.m_as(ureg.foot),
        "end_altitude": flight_line.altitude_msl.m_as(ureg.foot),
        "start_heading": flight_line.waypoint1.heading,
        "end_heading": flight_line.waypoint2.heading,
        "time_to_segment": (flight_line.length / aircraft.cruise_speed_at(flight_line.altitude_msl)).m_as(ureg.minute),
        "segment_type": "flight_line",
        "segment_name": flight_line.site_name,
        "distance": flight_line.length.m_as(ureg.nautical_mile)
    }


def process_flight_phase(
    start: Airport | Waypoint,
    end: Airport | Waypoint,
    phase_info: dict[str, Any],
    segment_name: str,
    override_segment_type: str | None = None,
) -> list[dict[str, Any]]:
    """Process a flight phase using the detailed ``phase_info``.

    For each sub-phase in ``phase_info["phases"]``, this function determines
    the segment type based on the altitude change:

    - If ascending, the phase is labeled ``"takeoff"`` when ``segment_name``
      is ``"Departure"``, otherwise ``"climb"``.
    - If descending, the phase is labeled ``"approach"`` when ``segment_name``
      is ``"Arrival"``, otherwise ``"descent"``.  A phase keyed
      ``"approach"`` (from an aircraft's ``approach_profile``) is always
      labeled ``"approach"``.
    - If no altitude change, the phase is labeled ``"transit"``.

    If ``override_segment_type`` is provided (e.g. ``"pattern"`` or
    ``"sampling"`` from a flight-pattern waypoint), it replaces the default
    ``"transit"`` label for level segments while climb/descent labels are
    preserved.

    Returns a list of record dictionaries for inclusion in the flight plan.
    """
    records = []
    dubins_path = phase_info["dubins_path"]
    full_geom = dubins_path.geometry
    total_geom_length = full_geom.length  # in geometry units (degrees)

    # Slice the Dubins arc per phase.  Prefer distance fractions when every
    # Dubins-backed phase carries a ``distance`` field, because climb/cruise/
    # descent fly at different ground speeds — slicing by time would put the
    # climb-top several nm short of where it actually occurs along the arc.
    # Fall back to time fractions when any phase lacks an explicit distance
    # (the legacy assumption of uniform groundspeed).
    #
    # Phases with explicit ``geometry`` entries (e.g., the terminal approach
    # segment from ``Aircraft.time_to_return``) use that geometry verbatim and
    # are excluded from the Dubins-slicing pool — otherwise the IFR-style
    # over-length of those phases would distort the fractions for the others.
    phase_items = list(phase_info["phases"].items())
    phase_times = []
    for _phase, details in phase_items:
        dt = (details["end_time"] - details["start_time"]).m_as(ureg.minute)
        phase_times.append(dt)

    dubins_phase_indices = [
        i for i, (_phase, details) in enumerate(phase_items)
        if details.get("geometry") is None
    ]
    dubins_phase_distances_nm: list[float | None] = []
    for i in dubins_phase_indices:
        dist_q = phase_items[i][1].get("distance")
        if dist_q is None:
            dubins_phase_distances_nm.append(None)
        else:
            dubins_phase_distances_nm.append(dist_q.m_as(ureg.nautical_mile))
    use_distance_fractions = (
        len(dubins_phase_distances_nm) > 0
        and all(d is not None and d > 0 for d in dubins_phase_distances_nm)
    )

    if use_distance_fractions:
        dubins_total = float(sum(d for d in dubins_phase_distances_nm if d is not None))
    else:
        dubins_total = float(sum(phase_times[i] for i in dubins_phase_indices))
    can_split = dubins_total > 0

    cumulative_frac = 0.0
    for i, (phase, details) in enumerate(phase_items):
        # Determine the segment type based on altitude information.
        # Use a 1-foot tolerance for floating-point noise from the Dubins solver.
        alt_diff_ft = (details["end_altitude"] - details["start_altitude"]).m_as(ureg.foot)
        if "segment_type" in details:
            # Explicit override on the phase itself (e.g. ``"loiter"``
            # set by climb-staging pauses in ``Aircraft._hybrid_path``).
            seg_type = details["segment_type"]
        elif phase == "approach":
            # Phase-name key wins: an explicit "approach" phase from
            # Aircraft.time_to_return is always the terminal arrival
            # segment regardless of the outer segment_name (which is
            # "Return" in the standard engine.py call path, not
            # "Arrival").
            seg_type = "approach"
        elif alt_diff_ft > 1.0:
            seg_type = "takeoff" if segment_name == "Departure" else "climb"
        elif alt_diff_ft < -1.0:
            seg_type = "approach" if segment_name == "Arrival" else "descent"
        else:
            seg_type = override_segment_type or "transit"

        start_heading = details.get("start_heading", getattr(start, "heading", None))
        end_heading   = details.get("end_heading", getattr(end, "heading", None))

        if "distance" in details:
            phase_distance_nm = details["distance"].m_as(ureg.nautical_mile)
        else:
            phase_distance_nm = None

        # If the caller attached an explicit geometry (e.g., the
        # terminal approach segment from Aircraft.time_to_return), use
        # it verbatim — no Dubins-slicing for this phase.  Otherwise
        # split the Dubins path proportionally by phase time within the
        # Dubins-only total.
        if details.get("geometry") is not None:
            phase_geom = details["geometry"]
        elif can_split:
            if use_distance_fractions:
                dist_q = details.get("distance")
                phase_metric = (
                    dist_q.m_as(ureg.nautical_mile) if dist_q is not None else 0.0
                )
            else:
                phase_metric = phase_times[i]

            if phase_metric > 0:
                from shapely.geometry import LineString as _LineString
                frac_start = cumulative_frac
                frac_end = min(1.0, cumulative_frac + phase_metric / dubins_total)

                start_dist = frac_start * total_geom_length
                end_dist = frac_end * total_geom_length

                # Extract sub-linestring using interpolation
                n_sample = max(2, int((frac_end - frac_start) * len(full_geom.coords)))
                dists = np.linspace(start_dist, end_dist, n_sample)
                points = [full_geom.interpolate(d) for d in dists]
                phase_geom = _LineString(points)

                cumulative_frac = frac_end
            else:
                phase_geom = full_geom
        else:
            phase_geom = full_geom

        # Get actual start/end coords from the sub-geometry
        geom_coords = list(phase_geom.coords)
        start_lon_g, start_lat_g = geom_coords[0][0], geom_coords[0][1]
        end_lon_g, end_lat_g = geom_coords[-1][0], geom_coords[-1][1]

        records.append({
            "geometry": phase_geom,
            "start_lat": start_lat_g,
            "start_lon": start_lon_g,
            "end_lat": end_lat_g,
            "end_lon": end_lon_g,
            "start_altitude": details["start_altitude"].m_as(ureg.foot),
            "end_altitude": details["end_altitude"].m_as(ureg.foot),
            "start_heading": start_heading,
            "end_heading": end_heading,
            "time_to_segment": (details["end_time"] - details["start_time"]).m_as(ureg.minute),
            "segment_type": seg_type,
            "segment_name": segment_name,
            "distance": phase_distance_nm
        })

    return records
