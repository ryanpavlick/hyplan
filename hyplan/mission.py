"""Several aircraft flying at once.

A :class:`Mission` puts flight plans on a shared UTC clock.  It tells you where
each aircraft is at any time and when two come close, and moves takeoff times
so that flights meet.

Positions follow the planned track at a steady speed within each segment, and
altitude changes evenly within a segment.  Holds and spiral climbs or descents
are flown as whole turns of their orbit.
"""

from __future__ import annotations

import datetime
import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations, pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from pint import Quantity
from pyproj import Geod

from .aircraft import Aircraft
from .exceptions import HyPlanValueError
from .planning import PlanIssue, compute_flight_plan, validate_flight_plan
from .units import ureg
from .waypoint import Waypoint

if TYPE_CHECKING:
    import geopandas as gpd

    from .moving_lines import MovingLinesAnnotation

__all__ = ["CloseApproach", "Mission", "MissionFlight"]

logger = logging.getLogger(__name__)

_GEOD = Geod(ellps="WGS84")
_STEP_S = 5.0
_PASS_WITHIN = ureg.Quantity(5.0, "nautical_mile")
_SAME_PASS_M = 0.1 * 1852.0
_CHORD_M = 20_000.0


#: Start and end (seconds after takeoff) and lat/lon points of a hold or spiral.
_Orbit = tuple[float, float, npt.NDArray[np.float64]]


@dataclass
class MissionFlight:
    """One aircraft's flight in a :class:`Mission`."""

    name: str
    plan: gpd.GeoDataFrame
    takeoff_time: datetime.datetime
    """UTC."""
    aircraft: Aircraft | None = None
    _sequence: list[Any] | None = field(default=None, repr=False)
    _plan_kwargs: dict[str, Any] = field(default_factory=dict, repr=False)
    _knots: npt.NDArray[np.float64] = field(init=False, repr=False)
    _orbits: list[_Orbit] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._knots, self._orbits = _knots(self.plan)

    @property
    def duration(self) -> Quantity:
        """Time from takeoff to landing."""
        return float(self._knots[-1, 0]) * ureg.second

    @property
    def landing_time(self) -> datetime.datetime:
        """UTC time at the end of the plan."""
        return self.takeoff_time + datetime.timedelta(seconds=float(self._knots[-1, 0]))

    def _at(self, seconds: Any) -> npt.NDArray[np.float64]:
        """Columns lat, lon, altitude (ft) at seconds after takeoff."""
        t = np.atleast_1d(np.asarray(seconds, dtype=float))
        k = self._knots
        out = np.column_stack([np.interp(t, k[:, 0], k[:, i]) for i in (1, 2, 3)])
        out[:, 1] = (out[:, 1] + 180.0) % 360.0 - 180.0
        return out

    def _with_takeoff(self, takeoff_time: datetime.datetime) -> MissionFlight:
        """The same flight at another time, replanned if the wind depends on it."""
        plan = self.plan
        if self._sequence is not None and self._plan_kwargs.get("wind_source") is not None:
            assert self.aircraft is not None
            plan = compute_flight_plan(
                self.aircraft, self._sequence, takeoff_time=takeoff_time, **self._plan_kwargs)
        return MissionFlight(
            self.name, plan, takeoff_time, self.aircraft, self._sequence, self._plan_kwargs)


@dataclass(frozen=True)
class CloseApproach:
    """A period when two aircraft are closer than both separation limits.

    An aircraft in a hold or spiral could be anywhere on its orbit, so the
    distance is then to the nearest part of the orbit.
    """

    flights: tuple[str, str]
    start: datetime.datetime
    end: datetime.datetime
    time: datetime.datetime
    """When they are horizontally closest."""
    horizontal: Quantity
    """Horizontal distance at ``time``."""
    vertical: Quantity
    """Altitude difference at ``time``."""
    latitude: float
    longitude: float
    """Position of the first aircraft at ``time``, or the nearest part of its orbit."""


class Mission:
    """Flights on a shared UTC clock.

    Times without a time zone are taken as UTC.

    Example::

        mission = Mission("Joint survey")
        mission.add("high", er2, high_lines, takeoff_time, takeoff_airport=kedw)
        mission.add("low", p3, low_lines, takeoff_time, takeoff_airport=kpmd)
        mission.meet("low", "high", at=(36.0, -119.0))
        mission.close_approaches()
    """

    def __init__(self, name: str = ""):
        self.name = name
        self._flights: dict[str, MissionFlight] = {}

    def __iter__(self) -> Iterator[MissionFlight]:
        return iter(self._flights.values())

    def __len__(self) -> int:
        return len(self._flights)

    def __getitem__(self, name: str) -> MissionFlight:
        try:
            return self._flights[name]
        except KeyError:
            raise HyPlanValueError(
                f"No flight named {name!r}; have {', '.join(self._flights) or 'none'}.") from None

    # -- building ------------------------------------------------------

    def add(
        self,
        name: str,
        aircraft: Aircraft,
        flight_sequence: Sequence[Any],
        takeoff_time: datetime.datetime,
        **plan_kwargs: Any,
    ) -> MissionFlight:
        """Plan a flight and add it.

        Args:
            name: Unique name for the flight.
            aircraft: Aircraft that flies it.
            flight_sequence: As for
                :func:`~hyplan.planning.compute_flight_plan`.
            takeoff_time: UTC takeoff time.
            **plan_kwargs: Passed to ``compute_flight_plan``, for example
                ``takeoff_airport`` and ``wind_source``.
        """
        takeoff_time = _utc(takeoff_time)
        sequence = list(flight_sequence)
        plan = compute_flight_plan(aircraft, sequence, takeoff_time=takeoff_time, **plan_kwargs)
        return self._store(MissionFlight(
            name, plan, takeoff_time, aircraft, sequence, dict(plan_kwargs)))

    def add_plan(
        self,
        name: str,
        plan: gpd.GeoDataFrame,
        takeoff_time: datetime.datetime,
        aircraft: Aircraft | None = None,
    ) -> MissionFlight:
        """Add a flight plan that is already computed.

        If its takeoff time is changed later, the plan is shifted but not
        recomputed, even if the wind would differ.
        """
        return self._store(MissionFlight(name, plan, _utc(takeoff_time), aircraft))

    def _store(self, flight: MissionFlight) -> MissionFlight:
        if flight.name in self._flights:
            raise HyPlanValueError(f"The mission already has a flight named {flight.name!r}.")
        self._flights[flight.name] = flight
        return flight

    @classmethod
    def from_moving_lines(
        cls,
        filepath: str | Path,
        aircraft: Aircraft | Mapping[str, Aircraft],
        **plan_kwargs: Any,
    ) -> Mission:
        """Plan every flight in a Moving Lines workbook.

        Args:
            filepath: The ``.xlsx`` file.
            aircraft: One aircraft for all flights, or a mapping from sheet
                name to aircraft.
            **plan_kwargs: Passed to ``compute_flight_plan``.
        """
        from .moving_lines import read_moving_lines

        flights = read_moving_lines(filepath)
        mission = cls(next((f.campaign for f in flights if f.campaign), ""))
        for flight in flights:
            if flight.takeoff_time is None:
                raise HyPlanValueError(f"Sheet {flight.name!r} has no date or start time.")
            if isinstance(aircraft, Mapping):
                if flight.name not in aircraft:
                    raise HyPlanValueError(f"No aircraft given for sheet {flight.name!r}.")
                flown_by = aircraft[flight.name]
            else:
                flown_by = aircraft
            mission.add(
                flight.name, flown_by, flight.waypoints, flight.takeoff_time, **plan_kwargs)
        return mission

    # -- where and when ------------------------------------------------

    def position_at(self, time: datetime.datetime) -> dict[str, Waypoint]:
        """Where each airborne flight is at *time*, with its track heading.

        Flights that have not taken off or have landed are left out.
        """
        time = _utc(time)
        positions: dict[str, Waypoint] = {}
        for flight in self:
            seconds = (time - flight.takeoff_time).total_seconds()
            end = float(flight._knots[-1, 0])
            if not 0.0 <= seconds <= end + 1e-3:  # landing_time is rounded
                continue
            seconds = min(seconds, end)
            before, here, after = flight._at(
                [max(0.0, seconds - 1.0), seconds, min(end, seconds + 1.0)])
            heading, _, moved = _GEOD.inv(before[1], before[0], after[1], after[0])
            positions[flight.name] = Waypoint(
                float(here[0]), float(here[1]), heading % 360.0 if moved > 1.0 else 0.0,
                float(here[2]) * ureg.foot, name=flight.name)
        return positions

    def track(
        self, name: str, interval: Quantity = ureg.Quantity(1.0, "minute"),
    ) -> pd.DataFrame:
        """Positions of one flight at a regular interval, and at landing.

        Returns:
            DataFrame with ``time`` (UTC), ``latitude``, ``longitude`` and
            ``altitude_ft``.
        """
        flight = self[name]
        step = interval.m_as(ureg.second)
        if step <= 0:
            raise HyPlanValueError("interval must be positive.")
        end = float(flight._knots[-1, 0])
        seconds = np.append(np.arange(0.0, end, step), end)
        where = flight._at(seconds)
        return pd.DataFrame({
            "time": pd.Timestamp(flight.takeoff_time) + pd.to_timedelta(seconds, unit="s").round("ms"),
            "latitude": where[:, 0], "longitude": where[:, 1], "altitude_ft": where[:, 2],
        })

    def separation(
        self, first: str, second: str, interval: Quantity = ureg.Quantity(1.0, "minute"),
    ) -> pd.DataFrame:
        """Distance between two flights while both are airborne.

        Returns:
            DataFrame with ``time`` (UTC), ``horizontal_nmi`` and
            ``vertical_ft``; empty if they are never airborne together.
        """
        step = interval.m_as(ureg.second)
        if step <= 0:
            raise HyPlanValueError("interval must be positive.")
        start, seconds, horizontal, vertical, _ = self._pair(first, second, step)
        return pd.DataFrame({
            "time": pd.Timestamp(start) + pd.to_timedelta(seconds, unit="s").round("ms"),
            "horizontal_nmi": horizontal / 1852.0, "vertical_ft": vertical,
        })

    def _pair(self, first: str, second: str, step: float) -> tuple[
        datetime.datetime, npt.NDArray[np.float64], npt.NDArray[np.float64],
        npt.NDArray[np.float64], npt.NDArray[np.float64],
    ]:
        a, b = self[first], self[second]
        start = max(a.takeoff_time, b.takeoff_time)
        length = (min(a.landing_time, b.landing_time) - start).total_seconds()
        seconds = np.append(np.arange(0.0, length, step), length) if length >= 0 else np.empty(0)
        at_a = a._at(seconds + (start - a.takeoff_time).total_seconds())
        at_b = b._at(seconds + (start - b.takeoff_time).total_seconds())
        horizontal = np.asarray(_GEOD.inv(at_a[:, 1], at_a[:, 0], at_b[:, 1], at_b[:, 0])[2])
        return start, seconds, horizontal, np.abs(at_a[:, 2] - at_b[:, 2]), at_a

    def close_approaches(
        self,
        horizontal: Quantity = ureg.Quantity(5.0, "nautical_mile"),
        vertical: Quantity = ureg.Quantity(1000.0, "foot"),
    ) -> list[CloseApproach]:
        """Periods when two flights are closer than both limits, in time order.

        Checks every 5 seconds along the planned tracks, and more finely where
        two flights are nearest.  An aircraft in a hold or a spiral climb or
        descent could be anywhere on its orbit, so the whole orbit counts.
        A planning aid: it does not replace deconfliction by the flight crews.
        """
        limit_m, limit_ft = horizontal.m_as(ureg.meter), vertical.m_as(ureg.foot)
        found: list[CloseApproach] = []
        for first, second in combinations(self._flights, 2):
            a, b = self[first], self[second]
            start, seconds = self._pair(first, second, _STEP_S)[:2]
            dist, height, where = _gap(a, b, start, seconds)
            fine = [
                _around(seconds, k) for k in _dips(dist, limit_m)
                # Nothing to gain where the distance hardly changes.
                if k in (0, len(dist) - 1) or max(dist[k - 1], dist[k + 1]) - dist[k] > 20.0]
            if fine:
                seconds = np.unique(np.concatenate([seconds, *fine]))
                dist, height, where = _gap(a, b, start, seconds)
            close = (dist < limit_m) & (height < limit_ft)
            edges = np.flatnonzero(np.diff(np.concatenate([[0], close.astype(int), [0]])))
            for i, j in zip(edges[::2], edges[1::2], strict=True):
                k = int(i + np.argmin(dist[i:j]))
                found.append(CloseApproach(
                    (first, second), _later(start, seconds[i]), _later(start, seconds[j - 1]),
                    _later(start, seconds[k]),
                    (float(dist[k]) * ureg.meter).to("nautical_mile"),
                    float(height[k]) * ureg.foot,
                    float(where[k, 0]), float(where[k, 1])))
        return sorted(found, key=lambda c: c.start)

    def time_at(
        self, name: str, point: Any, within: Quantity = _PASS_WITHIN,
    ) -> datetime.datetime:
        """When a flight first passes a place.

        Args:
            name: Flight name.
            point: ``(latitude, longitude)``, or anything with ``latitude``
                and ``longitude``.
            within: How near counts as passing.

        Raises:
            HyPlanValueError: If the flight never comes that near.
        """
        flight = self[name]
        return _later(flight.takeoff_time, _pass_seconds(flight, _latlon(point), within))

    # -- timing --------------------------------------------------------

    def set_takeoff(self, name: str, takeoff_time: datetime.datetime) -> MissionFlight:
        """Change a flight's takeoff time, replanning it if it uses a ``wind_source``."""
        self._flights[name] = self[name]._with_takeoff(_utc(takeoff_time))
        return self._flights[name]

    def arrive_at(
        self, name: str, point: Any, time: datetime.datetime,
        within: Quantity = _PASS_WITHIN,
    ) -> datetime.datetime:
        """Set a flight's takeoff so that it first passes *point* at *time*.

        Returns:
            The new takeoff time.

        Raises:
            HyPlanValueError: If it never passes within *within* of the point.
        """
        where, time = _latlon(point), _utc(time)
        flight = self[name]
        best, off = flight, float("inf")
        for _ in range(8):  # the wind, and so the flying time, can change with takeoff
            arrival = _later(flight.takeoff_time, _pass_seconds(flight, where, within))
            late = (arrival - time).total_seconds()
            if abs(late) < abs(off):
                best, off = flight, late
            if abs(off) < 1.0:
                break
            flight = flight._with_takeoff(
                flight.takeoff_time - datetime.timedelta(seconds=late))
        else:
            logger.warning(
                "%s will be %.0f s %s at the meeting point.",
                name, abs(off), "late" if off > 0 else "early")
        self._flights[name] = best
        return best.takeoff_time

    def meet(
        self, name: str, leader: str, at: Any,
        lag: Quantity = ureg.Quantity(0.0, "minute"),
        within: Quantity = _PASS_WITHIN,
    ) -> datetime.datetime:
        """Set a flight's takeoff so that it reaches a place with another.

        Args:
            name: Flight to move.
            leader: Flight to meet; it is not changed.
            at: Where to meet.  Both flights must already pass it.
            lag: How long after the leader to arrive; negative for before.
            within: How near counts as passing.

        Returns:
            The new takeoff time.
        """
        if name == leader:
            raise HyPlanValueError("A flight cannot meet itself.")
        return self.arrive_at(
            name, at,
            self.time_at(leader, at, within) + datetime.timedelta(seconds=lag.m_as(ureg.second)),
            within)

    # -- reporting -----------------------------------------------------

    def summary(self) -> pd.DataFrame:
        """One row per flight: aircraft, times, distance and peak altitude."""
        return pd.DataFrame([{
            "flight": f.name,
            "aircraft": f.aircraft.aircraft_type if f.aircraft else "",
            "takeoff": f.takeoff_time,
            "landing": f.landing_time,
            "hours": float(f._knots[-1, 0]) / 3600.0,
            "distance_nmi": float(f.plan["distance"].sum()),
            "max_altitude_ft": float(f._knots[:, 3].max()),
        } for f in self], columns=[
            "flight", "aircraft", "takeoff", "landing", "hours", "distance_nmi",
            "max_altitude_ft"])

    def check(self, **kwargs: Any) -> dict[str, list[PlanIssue]]:
        """Run :func:`~hyplan.planning.validate_flight_plan` on each flight.

        Flights without an aircraft cannot be checked and are left out.
        ``kwargs`` are passed on, for example ``check_terrain=True``.
        """
        return {
            f.name: validate_flight_plan(f.plan, f.aircraft, **kwargs)
            for f in self if f.aircraft is not None
        }

    def to_excel(
        self, filepath: str | Path, mission_name: str | None = None,
        annotations: Sequence[MovingLinesAnnotation] = (),
    ) -> None:
        """Write a Moving Lines workbook with one sheet per flight.

        ``annotations`` go on its sheet of special points.  Sheet names are
        shortened to 31 characters, and characters that Excel does not allow
        become ``-``.
        """
        from .exports.excel import _sheet_names, _write_working_book

        if not self._flights:
            raise HyPlanValueError("The mission has no flights.")
        wanted = []
        for f in self:
            # Moving Lines looks for the aircraft in the sheet name.
            kind = f.aircraft.aircraft_type if f.aircraft else ""
            wanted.append(f.name if kind in f.name else f"{kind} {f.name}")
        # Marks refer to the sheet, so they need its final name.
        sheet_of = dict(zip(self._flights, _sheet_names(wanted), strict=True))
        sheets = [(sheet_of[f.name], f.plan, f.takeoff_time) for f in self]
        special = []
        areas = 0
        for mark in annotations:
            areas += mark.kind == "polygon"
            for i, (lat, lon) in enumerate(mark.points, start=1):
                label = f"pg{areas:02d}_{i:02d}" if mark.kind == "polygon" else mark.label
                special.append((
                    label, mark.kind, lat, lon, sheet_of.get(mark.flight, mark.flight),
                    mark.minutes, mark.comment))
        _write_working_book(
            str(filepath), sheets, self.name if mission_name is None else mission_name,
            special)


def _utc(time: datetime.datetime) -> datetime.datetime:
    if time.tzinfo is None:
        return time.replace(tzinfo=datetime.timezone.utc)
    return time.astimezone(datetime.timezone.utc)


def _later(time: datetime.datetime, seconds: float) -> datetime.datetime:
    return time + datetime.timedelta(seconds=float(seconds))


def _latlon(point: Any) -> tuple[float, float]:
    if hasattr(point, "latitude"):
        return float(point.latitude), float(point.longitude)
    lat, lon = point
    return float(lat), float(lon)


_NUMBERS = (
    "time_to_segment", "start_lat", "start_lon", "end_lat", "end_lon",
    "start_altitude", "end_altitude")


def _knots(plan: gpd.GeoDataFrame) -> tuple[npt.NDArray[np.float64], list[_Orbit]]:
    """Rows of seconds, latitude, unwrapped longitude, altitude (ft); and the orbits."""
    if len(plan) == 0:
        raise HyPlanValueError("The flight plan is empty.")
    if "sortie" in plan and plan["sortie"].nunique() > 1:
        raise HyPlanValueError("Add each sortie as its own flight.")
    for column in _NUMBERS:
        values = pd.to_numeric(plan[column], errors="coerce").to_numpy(dtype=float)
        bad = np.flatnonzero(~np.isfinite(values))
        if len(bad):
            raise HyPlanValueError(
                f"The flight plan has no {column} in row{'s' if len(bad) > 1 else ''} "
                f"{', '.join(str(i + 1) for i in bad)}.  Fill in every row first.")
    knots: list[tuple[float, float, float, float]] = []
    orbits: list[_Orbit] = []
    clock = speed = 0.0
    for _, row in plan.iterrows():
        seconds = float(row["time_to_segment"]) * 60.0
        low, high = float(row["start_altitude"]), float(row["end_altitude"])
        points = [(float(row["start_lon"]), float(row["start_lat"]))]
        if row["geometry"] is not None and row["geometry"].geom_type == "LineString":
            points += [(c[0], c[1]) for c in row["geometry"].coords[1:-1]]
        points.append((float(row["end_lon"]), float(row["end_lat"])))
        fine = points[:1]
        for a, b in pairwise(points):
            chord = _GEOD.inv(*a, *b)[2]
            if chord > _CHORD_M:  # long legs are great circles, not straight in lat/lon
                fine += _GEOD.npts(*a, *b, int(chord // _CHORD_M))
            fine.append(b)
        xy = np.array(fine, dtype=float)
        length = _along(xy)[-1]
        flown = pd.to_numeric(row.get("distance"), errors="coerce") * 1852.0
        if not flown > 0:  # holds during a climb have no distance
            flown = speed * seconds
        elif seconds > 0:
            speed = flown / seconds
        if length > 1.0 and _GEOD.inv(*points[0], *points[-1])[2] < 1.0:
            # The geometry of a hold or spiral is one turn, however long it lasts.
            if row.get("segment_type") == "loiter" or abs(flown / length - 1.0) > 0.02:
                orbits.append((clock, clock + seconds, xy[:, ::-1]))
            turns = max(1, round(flown / length))
            xy = np.vstack([np.tile(xy[:-1], (turns, 1)), xy[-1:]])
        gone = _along(xy)
        share = gone / gone[-1] if gone[-1] > 0 else np.linspace(0.0, 1.0, len(xy))
        knots += [
            (clock + seconds * s, lat, lon, low + (high - low) * s)
            for s, (lon, lat) in zip(share, xy, strict=True)]
        clock += seconds
    out = np.array(knots)
    out[:, 2] = np.degrees(np.unwrap(np.radians(out[:, 2])))
    return out, orbits


def _along(xy: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Meters from the first lon/lat point to each point."""
    return np.concatenate([[0.0], np.cumsum(
        _GEOD.inv(xy[:-1, 0], xy[:-1, 1], xy[1:, 0], xy[1:, 1])[2])])


def _gap(
    a: MissionFlight, b: MissionFlight, start: datetime.datetime,
    seconds: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Least distance (m), altitude difference (ft) and the first flight's lat/lon.

    A flight in a hold or spiral may be anywhere on its orbit.
    """
    times = [seconds + (start - f.takeoff_time).total_seconds() for f in (a, b)]
    at_a, at_b = a._at(times[0]), b._at(times[1])
    dist = np.asarray(_GEOD.inv(at_a[:, 1], at_a[:, 0], at_b[:, 1], at_b[:, 0])[2])
    where = at_a[:, :2].copy()
    # Which orbit each is on; -1 for none.
    on = []
    for flight, t in zip((a, b), times, strict=True):
        orbit = np.full(len(t), -1)
        for i, (begin, end, _) in enumerate(flight._orbits):
            orbit[(t >= begin) & (t <= end)] = i
        on.append(orbit)
    for i, j in set(zip(*(o.tolist() for o in on), strict=True)) - {(-1, -1)}:
        rows = np.flatnonzero((on[0] == i) & (on[1] == j))
        if i >= 0 and j >= 0:  # the same answer for as long as both are in orbit
            ring_a, ring_b = a._orbits[i][2], b._orbits[j][2]
            pa, pb = np.repeat(ring_a, len(ring_b), axis=0), np.tile(ring_b, (len(ring_a), 1))
            pa, pb = pa[None], pb[None]
        elif i >= 0:
            pa, pb = a._orbits[i][2][None], at_b[rows, None, :2]
        else:
            pa, pb = at_a[rows, None, :2], b._orbits[j][2][None]
        pa, pb = np.broadcast_arrays(pa, pb)
        away = np.asarray(_GEOD.inv(pa[..., 1], pa[..., 0], pb[..., 1], pb[..., 0])[2])
        nearest = away.argmin(axis=1)
        dist[rows] = away.min(axis=1)
        where[rows] = pa[np.arange(len(pa)), nearest]
    return dist, np.abs(at_a[:, 2] - at_b[:, 2]), where


def _dips(dist: npt.NDArray[np.float64], limit: float) -> npt.NDArray[np.intp]:
    """Samples nearer than their neighbours that may be within *limit* between samples."""
    if len(dist) == 0:
        return np.empty(0, dtype=np.intp)
    reach = float(np.abs(np.diff(dist)).max(initial=0.0))
    padded = np.concatenate([[np.inf], dist, [np.inf]])
    return np.flatnonzero(
        (dist <= padded[:-2]) & (dist <= padded[2:]) & (dist <= limit + reach))


def _around(seconds: npt.NDArray[np.float64], k: int) -> npt.NDArray[np.float64]:
    """Fine steps from the sample before *k* to the one after."""
    return np.linspace(seconds[max(k - 1, 0)], seconds[min(k + 1, len(seconds) - 1)], 201)


def _pass_seconds(
    flight: MissionFlight, where: tuple[float, float], within: Quantity,
) -> float:
    """Seconds after takeoff of the nearest point of the first pass."""
    def away(seconds: npt.NDArray[Any]) -> npt.NDArray[np.float64]:
        at = flight._at(seconds)
        n = len(at)
        return np.asarray(_GEOD.inv(
            at[:, 1], at[:, 0], np.full(n, where[1]), np.full(n, where[0]))[2])

    end = float(flight._knots[-1, 0])
    limit = within.m_as(ureg.meter)
    seconds = np.append(np.arange(0.0, end, _STEP_S), end)
    dist = away(seconds)
    dips = _dips(dist, max(limit, float(dist.min())))
    fine = np.array([_around(seconds, k) for k in dips])
    depth = away(fine.ravel()).reshape(fine.shape)
    times = fine[np.arange(len(fine)), depth.argmin(axis=1)]
    nearest = depth.min(axis=1)
    passes = np.flatnonzero(nearest <= limit)
    if len(passes) == 0:
        raise HyPlanValueError(
            f"{flight.name} never passes within {within.m_as(ureg.nautical_mile):g} nmi of "
            f"{where[0]:.3f}, {where[1]:.3f}; it comes no nearer than "
            f"{nearest.min() / 1852:.1f} nmi.")
    # A flight can go by more than once before it leaves the area.  Take the
    # first time that it is about as near as it gets.
    left = np.flatnonzero((seconds > times[passes[0]]) & (dist > limit))
    if len(left):
        passes = passes[(times[passes] < seconds[left[0]]) | (passes == passes[0])]
    good = passes[nearest[passes] <= nearest[passes].min() + _SAME_PASS_M]
    return float(times[good[0]])
