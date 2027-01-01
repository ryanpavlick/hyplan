"""Checks that a computed flight plan is within aircraft and terrain limits."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pint import Quantity

from ..aircraft import Aircraft
from ..exceptions import HyPlanValueError
from ..geometry import haversine
from ..units import ureg

logger = logging.getLogger(__name__)

__all__ = ["PlanIssue", "validate_flight_plan"]

_TERRAIN_SAMPLE_M = 250.0


@dataclass
class PlanIssue:
    """One problem found in a flight plan.

    Attributes:
        code: ``"endurance"``, ``"service_ceiling"``, ``"terrain_clearance"``
            or ``"terrain_not_checked"``.
        message: Human-readable description.
        segments: Index labels of the affected plan rows (empty when the
            issue concerns the whole plan).
    """

    code: str
    message: str
    segments: list[Any] = field(default_factory=list)


def validate_flight_plan(
    plan: gpd.GeoDataFrame,
    aircraft: Aircraft,
    *,
    max_endurance: float | None = None,
    reserve: float = 0.0,
    check_terrain: bool = False,
    dem_file: str | None = None,
    min_terrain_clearance: Quantity = ureg.Quantity(1000, "foot"),
    airport_radius: Quantity = ureg.Quantity(5, "nautical_mile"),
) -> list[PlanIssue]:
    """Check one sortie's flight plan against endurance, ceiling and terrain.

    ``compute_flight_plan`` and ``plan_sorties`` already run the endurance and
    ceiling checks and log any issues.  Call this to get the issues as a list,
    to set a reserve, or to check terrain.

    A planning aid, not a substitute for the flight crew's own checks.

    Args:
        plan: One sortie from :func:`~hyplan.planning.compute_flight_plan` or
            :func:`~hyplan.flight_optimizer.plan_sorties`.
        aircraft: Aircraft that will fly it.
        max_endurance: Endurance limit in hours.  Defaults to
            ``aircraft.endurance``; if neither is set the check is skipped.
        reserve: Hours of endurance to keep in hand.
        check_terrain: Also check terrain clearance, downloading Copernicus
            GLO-30 tiles for the plan's whole extent.
        dem_file: DEM GeoTIFF (EPSG:4326, meters) to use instead of
            downloading.  Implies ``check_terrain``.
        min_terrain_clearance: Required height above terrain directly below
            the track.  Altitude is interpolated linearly within each
            segment, so clearance while climbing or descending is approximate.
        airport_radius: Terrain is not checked within this distance of the
            takeoff and landing points.

    Returns:
        List of :class:`PlanIssue`; empty if no check failed.

    Raises:
        HyPlanValueError: If the plan covers more than one sortie.
    """
    if "sortie" in plan and plan["sortie"].nunique() > 1:
        raise HyPlanValueError("Validate each sortie separately.")
    issues: list[PlanIssue] = []

    if max_endurance is None and aircraft.endurance is not None:
        max_endurance = aircraft.endurance.m_as(ureg.hour)
    if max_endurance is not None:
        hours = float(plan["time_to_segment"].sum()) / 60.0
        if hours + reserve > max_endurance:
            with_reserve = f" plus {reserve:.2f} h reserve" if reserve else ""
            issues.append(PlanIssue(
                "endurance",
                f"Flight takes {hours:.2f} h{with_reserve}, over the "
                f"{max_endurance:.2f} h endurance limit.",
            ))

    ceiling_ft = aircraft.service_ceiling.m_as(ureg.foot)
    top_ft = plan[["start_altitude", "end_altitude"]].astype(float).max(axis=1)
    too_high = plan.index[top_ft > ceiling_ft + 1.0]
    if len(too_high):
        issues.append(PlanIssue(
            "service_ceiling",
            f"{len(too_high)} segment(s) reach {top_ft.max():.0f} ft, above the "
            f"{ceiling_ft:.0f} ft service ceiling of {aircraft.aircraft_type}.",
            list(too_high),
        ))

    if check_terrain or dem_file is not None:
        issues.extend(_terrain_issues(
            plan, dem_file,
            min_terrain_clearance.m_as(ureg.meter), airport_radius.m_as(ureg.meter),
        ))
    return issues


def log_plan_issues(
    plan: gpd.GeoDataFrame, aircraft: Aircraft, *,
    max_endurance: float | None = None, label: str = "Flight plan",
) -> None:
    """Run the checks that need no terrain data and log each issue as a warning."""
    for issue in validate_flight_plan(plan, aircraft, max_endurance=max_endurance):
        logger.warning(f"{label}: {issue.message}")


def _terrain_issues(
    plan: gpd.GeoDataFrame, dem_file: str | None, min_clearance_m: float, radius_m: float,
) -> list[PlanIssue]:
    """Check clearance below the track, away from the takeoff and landing points."""
    from ..terrain import generate_demfile, get_elevations_from_grid, load_dem

    skip_near = []
    if plan.iloc[0]["segment_type"] == "takeoff":
        skip_near.append((plan.iloc[0]["start_lat"], plan.iloc[0]["start_lon"]))
    if plan.iloc[-1]["segment_type"] in ("approach", "descent"):
        skip_near.append((plan.iloc[-1]["end_lat"], plan.iloc[-1]["end_lon"]))

    samples = []
    unchecked = []
    for label, row in plan.iterrows():
        alts_ft = (row["start_altitude"], row["end_altitude"])
        if any(pd.isna(a) for a in alts_ft):
            unchecked.append(label)
            continue
        length_m = float(row["distance"] or 0.0) * 1852.0
        fraction = np.linspace(0.0, 1.0, max(2, int(length_m / _TERRAIN_SAMPLE_M) + 1))
        points = [row.geometry.interpolate(f, normalized=True) for f in fraction] \
            if row.geometry.geom_type == "LineString" else [row.geometry] * len(fraction)
        lats = np.array([p.y for p in points])
        lons = np.array([p.x for p in points])
        keep = np.ones(len(lats), dtype=bool)
        for lat, lon in skip_near:
            keep &= haversine(lats, lons, lat, lon) > radius_m
        alts_m = np.interp(fraction, [0.0, 1.0], [float(a) * 0.3048 for a in alts_ft])
        if keep.any():
            samples.append((label, lats[keep], lons[keep], alts_m[keep]))

    low: list[tuple[float, Any]] = []
    if samples and dem_file is None:
        try:
            dem_file = generate_demfile(
                np.concatenate([s[1] for s in samples]), np.concatenate([s[2] for s in samples]))
        except FileNotFoundError:
            # No tiles exist for the whole area, as over open ocean.
            unchecked += [s[0] for s in samples]
            samples = []
    if samples:
        assert dem_file is not None
        dem = load_dem(dem_file)
        west, south, east, north = dem.bounds
        for label, lats, lons, alts_m in samples:
            inside = (lats >= south) & (lats <= north) & (lons >= west) & (lons <= east)
            ground = get_elevations_from_grid(lats[inside], lons[inside], dem).astype(float)
            valid = np.isfinite(ground)
            if dem.nodata is not None:
                valid &= ground != dem.nodata
            if not inside.all() or not valid.all():
                unchecked.append(label)
            clearance = (alts_m[inside] - ground)[valid]
            if clearance.size and clearance.min() < min_clearance_m:
                low.append((float(clearance.min()), label))

    issues = []
    if low:
        worst_m, worst_label = min(low, key=lambda item: item[0])
        issues.append(PlanIssue(
            "terrain_clearance",
            f"{len(low)} segment(s) come within {min_clearance_m / 0.3048:.0f} ft of "
            f"terrain; the lowest clearance is {worst_m / 0.3048:.0f} ft on "
            f"'{plan.loc[worst_label, 'segment_name']}'.",
            [label for _, label in low],
        ))
    if unchecked:
        issues.append(PlanIssue(
            "terrain_not_checked",
            f"Terrain could not be fully checked for {len(unchecked)} segment(s): "
            "no altitude, or no DEM coverage (such as open ocean).",
            unchecked,
        ))
    return issues
