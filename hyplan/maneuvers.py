"""Build a flight from maneuvers instead of waypoints.

:class:`FlightBuilder` tracks the aircraft's position, heading and altitude
while you tell it what to do next ("turn left 90 degrees, fly 200 km, climb to
60,000 ft") and works out the waypoints.  The result is an ordinary flight
sequence for :func:`~hyplan.planning.compute_flight_plan`.

The maneuver-by-maneuver approach follows Leslie Lait's Goddard Flight Planner.
"""

from __future__ import annotations

import copy
import datetime
import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from pint import Quantity

from .aircraft import Aircraft
from .airports import Airport
from .exceptions import HyPlanValueError
from .flight_line import FlightLine
from .pattern import Pattern
from .planning.engine import _validate_wind_args, compute_flight_plan
from .planning.segments import _GEOD, _GRAVITY_MS2, _laid_out_record, arc_end
from .units import ureg
from .waypoint import Waypoint
from .winds.utils import _resolve_wind_uv

if TYPE_CHECKING:
    import geopandas as gpd

    from .aircraft import ClimbPlan
    from .winds import WindField

__all__ = ["FlightBuilder"]

# compute_flight_plan extends flight lines by these distances (nautical miles).
_RUN_IN_NMI = 5.0
_RUN_OUT_NMI = 1.0

_MIN_TURN_DEG = 0.5

# Published procedures have short legs up to about twice as steep as the
# aircraft's own climb or descent; follow() refuses anything steeper than this.
_STEEPEST_ROUTE = 3.0

# Just under halfway around the world, where the shortest path changes sides.
_LONGEST_LEG_M = 19_900_000.0


class FlightBuilder:
    """Build a flight one maneuver at a time.

    Every maneuver starts where the last one ended and returns the builder, so
    calls can be chained::

        plan = (
            FlightBuilder(NASA_ER2(), Airport("KEDW"))
            .takeoff(60_000 * ureg.feet, heading=235)
            .cruise_climb_to((22.07, -138.62))
            .turn(-90)
            .fly(distance=200 * ureg.km)
            .land()
            .plan()
        )

    Loops and conditions are ordinary Python.

    The aircraft holds its ground track, so wind changes times and the ground
    covered in a climb or a timed leg, but not the shape of a turn.  Give the
    wind here, not to :meth:`plan`, because it affects where maneuvers end.

    Args:
        aircraft: Aircraft that will fly the plan.
        start: Departure :class:`~hyplan.airports.Airport` (call
            :meth:`takeoff` first), or a :class:`~hyplan.waypoint.Waypoint`
            with an altitude to start in the air.
        wind_speed: Constant wind speed; needs ``wind_direction``.
        wind_direction: Direction the wind blows from, in degrees true.
        wind_source: Wind field, instead of a constant wind.
        takeoff_time: UTC takeoff time; required for gridded wind fields.
    """

    def __init__(
        self,
        aircraft: Aircraft,
        start: Airport | Waypoint,
        *,
        wind_speed: Quantity | None = None,
        wind_direction: float | None = None,
        wind_source: WindField | None = None,
        takeoff_time: datetime.datetime | None = None,
    ):
        _validate_wind_args(wind_speed, wind_direction, wind_source, takeoff_time)
        self.aircraft = aircraft
        self.takeoff_airport: Airport | None = None
        self.return_airport: Airport | None = None
        self.takeoff_time = takeoff_time
        self._wind = {
            "wind_speed": wind_speed,
            "wind_direction": wind_direction,
            "wind_source": wind_source,
        }
        self._items: list[FlightLine | Waypoint | Pattern] = []
        self._minutes = 0.0
        self._count = 0
        if isinstance(start, Waypoint):
            if start.altitude_msl is None:
                raise HyPlanValueError("The starting waypoint needs an altitude.")
            first = copy.copy(start)
            first.segment_type = None
            self._items.append(first)
            if first.delay is not None:
                self._minutes = float(first.delay.m_as(ureg.minute))
        else:
            self.takeoff_airport = start

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    @property
    def position(self) -> Waypoint:
        """Where the aircraft is now: latitude, longitude, heading and altitude."""
        return copy.copy(self._here)

    @property
    def sequence(self) -> list[FlightLine | Waypoint | Pattern]:
        """The flight so far, as a sequence for ``compute_flight_plan``."""
        return [copy.copy(i) if isinstance(i, Waypoint) else i for i in self._items]

    @property
    def _here(self) -> Waypoint:
        if self.return_airport is not None:
            raise HyPlanValueError("The flight has already landed.")
        if not self._items:
            raise HyPlanValueError("The aircraft is on the ground; call takeoff() first.")
        last = self._items[-1]
        assert isinstance(last, Waypoint)
        return last

    @property
    def _altitude(self) -> Quantity:
        altitude = self._here.altitude_msl
        assert altitude is not None
        return altitude

    def _time(self) -> datetime.datetime | None:
        if self.takeoff_time is None:
            return None
        return self.takeoff_time + datetime.timedelta(minutes=self._minutes)

    def _name(self, name: str | None) -> str:
        self._count += 1
        return name or f"WP{self._count}"

    def _wind_uv(self, lat: float, lon: float, altitude: Quantity) -> tuple[float, float]:
        return _resolve_wind_uv(lat, lon, altitude, self._time(), **self._wind) or (0.0, 0.0)  # type: ignore[arg-type]

    def _leg(
        self, kind: str, lat: float, lon: float, heading: float, altitude: Quantity,
        *, name: str | None = None, speed: Quantity | None = None,
    ) -> None:
        """Append a leg of the given LAID_OUT_LEGS kind ending at this state."""
        here = self._here
        end = Waypoint(
            lat, (lon + 180.0) % 360.0 - 180.0, float(heading),
            altitude_msl=altitude)
        start = copy.copy(here)
        start.segment_type, start.speed = kind, speed
        # Solve before changing anything, so a failed maneuver leaves no trace.
        record = _laid_out_record(
            start, end, self.aircraft, segment_time=self._time(), **self._wind)  # type: ignore[arg-type]
        end.name = self._name(name)
        here.segment_type, here.speed = start.segment_type, start.speed
        self._minutes += record["time_to_segment"]
        self._items.append(end)

    def _ahead(self, distance_m: float) -> tuple[float, float, float]:
        """Latitude, longitude and heading after flying straight on."""
        here = self._here
        lon, lat, back = _GEOD.fwd(here.longitude, here.latitude, here.heading, distance_m)
        return float(lat), float(lon), float((back + 180.0) % 360.0)

    def _straight(
        self, kind: str, distance_m: float, altitude: Quantity,
        *, name: str | None = None, speed: Quantity | None = None,
    ) -> None:
        self._leg(kind, *self._ahead(distance_m), altitude, name=name, speed=speed)

    def _cruise_minutes(
        self, lat: float, lon: float, start: Quantity, end: Quantity, speed: Quantity | None,
    ) -> float:
        """Time to fly from here to a location at cruise speed, between two altitudes."""
        here = self._here
        leg = Waypoint(
            here.latitude, here.longitude, here.heading, altitude_msl=start,
            segment_type="level_leg", speed=speed)
        record = _laid_out_record(
            leg, Waypoint(lat, lon, here.heading, altitude_msl=end), self.aircraft,
            segment_time=self._time(), **self._wind)  # type: ignore[arg-type]
        return float(record["time_to_segment"])

    def _profile_minutes(self, start: Quantity, end: Quantity) -> float:
        """Time the aircraft itself takes to change altitude."""
        solve = self.aircraft._climb if end > start else self.aircraft._descend
        return float(solve(start, end)[0].m_as(ureg.minute))

    def _check_rate(self, start: Quantity, end: Quantity, minutes: float) -> None:
        """Raise if the aircraft cannot change altitude in this time."""
        needed = self._profile_minutes(start, end)
        if minutes < needed * 0.999:
            raise HyPlanValueError(
                f"The {self.aircraft.aircraft_type} cannot change altitude that fast: "
                f"{start.m_as(ureg.foot):.0f} to {end.m_as(ureg.foot):.0f} ft needs "
                f"{needed:.1f} minutes, but the leg takes only {minutes:.1f}.")

    def _vertical(
        self, altitude: Quantity, at: tuple[float, float, float] | None = None,
    ) -> tuple[str, float]:
        """Leg kind and ground distance (m) needed to reach *altitude*.

        *at* is the latitude, longitude and heading where the change starts,
        by default the current ones.
        """
        start = self._altitude
        climbing = altitude > start
        solve = self.aircraft._climb if climbing else self.aircraft._descend
        here = self._here
        lat0, lon0, track = at or (here.latitude, here.longitude, here.heading)
        heading = math.radians(track)
        distance = solve(start, altitude)[1].m_as(ureg.meter)
        for _ in range(2):
            lon, lat, _ = _GEOD.fwd(lon0, lat0, track, distance / 2.0)
            u, v = self._wind_uv(lat, lon, (start + altitude) / 2.0)
            along = u * math.sin(heading) + v * math.cos(heading)
            distance = solve(
                start, altitude, wind_along_track=along * ureg.meter / ureg.second,
            )[1].m_as(ureg.meter)
        if distance <= 0:
            raise HyPlanValueError("The headwind is too strong to make progress.")
        return ("climb_leg" if climbing else "descent_leg"), distance

    def _differs(self, altitude: Quantity) -> bool:
        return bool(abs((altitude - self._altitude).m_as(ureg.foot)) > 1.0)

    def _cruise_before_change(
        self, distance: float, target: Quantity, cruise: Callable[[float], None],
    ) -> bool:
        """Cruise ahead, leaving just the room needed to reach *target* at the end.

        The room depends on the altitude, wind and track where the cruise
        ends, so fly it until the two agree.  Returns False, with nothing
        flown, if the whole distance can be cruised to end at *target*.
        """
        start = _Undo(self)
        room = self._vertical(target)[1] if self._differs(target) else 0.0
        for _ in range(10):
            room = min(room, distance)
            start.restore()
            if distance - room > 1.0:
                cruise(distance - room)
            needed = self._vertical(target)[1] if self._differs(target) else 0.0
            if needed > distance + 1.0 and distance - room <= 1.0:
                raise _no_room(needed, distance)
            if abs(needed - room) < 1.0:
                break
            room = needed
        if room < 1.0:
            start.restore()
            return False
        return True

    # ------------------------------------------------------------------
    # Takeoff and landing
    # ------------------------------------------------------------------

    def takeoff(
        self,
        altitude: Quantity,
        *,
        heading: float | None = None,
        toward: Waypoint | Airport | tuple[float, float] | None = None,
        spiral: bool = False,
        climb_plan: ClimbPlan | str | None = "auto",
        name: str | None = None,
    ) -> FlightBuilder:
        """Take off and climb straight out to *altitude*, or spiral up to it.

        Give either ``heading`` or a location to climb ``toward``; a spiral
        needs neither.

        Args:
            altitude: Altitude (MSL) to climb to.
            heading: Initial true heading, in degrees.
            toward: Location to climb toward.
            spiral: Climb in right-hand circles over the airport, without holds.
            climb_plan: Holds during the climb.  ``"auto"`` uses the
                aircraft's typical ones; ``None`` climbs without stopping.
            name: Name for the waypoint at the end of the climb.
        """
        airport = self.takeoff_airport
        if airport is None or self._items:
            raise HyPlanValueError("takeoff() must be the first maneuver, from an airport.")
        if spiral and heading is None and toward is None:
            heading = 0.0
        if (heading is None) == (toward is None):
            raise HyPlanValueError("Give takeoff() either heading or toward.")
        if altitude <= airport.elevation:
            raise HyPlanValueError("The takeoff altitude must be above the airport.")
        if toward is not None:
            lat, lon = _location(toward)
            heading = _GEOD.inv(airport.longitude, airport.latitude, lon, lat)[0]
        assert heading is not None
        if spiral:
            climb_plan = None
        elif climb_plan == "auto":
            policy = self.aircraft.typical_climb_out
            climb_plan = policy.explicit_climb_plan if policy is not None else None
        elif isinstance(climb_plan, str):
            raise HyPlanValueError(
                f'climb_plan must be a ClimbPlan, None, or "auto"; got {climb_plan!r}.')
        holds = sorted(
            (
                (level, duration) for level, duration in climb_plan.pauses
                if airport.elevation < level <= altitude
            ),
            key=lambda hold: hold[0].m_as(ureg.foot),
        ) if climb_plan is not None else []

        try:
            self._items.append(Waypoint(
                airport.latitude, airport.longitude, float(heading),
                altitude_msl=airport.elevation, name=airport.icao_code))
            for level, duration in holds:
                if (level - self._altitude).m_as(ureg.foot) > 1.0:
                    self._straight("takeoff_leg", self._vertical(level)[1], level)
                self.hold(duration)
            if spiral:
                self.spiral(altitude, name=name)
            elif (altitude - self._altitude).m_as(ureg.foot) > 1.0:
                self._straight(
                    "takeoff_leg", self._vertical(altitude)[1], altitude, name=name)
            elif name:
                self._here.name = name
        except Exception:
            self._items, self._minutes, self._count = [], 0.0, 0
            raise
        return self

    def land(self, airport: Airport | None = None) -> FlightBuilder:
        """Return to *airport* (default: the departure airport) and land.

        This flies the trip back and the descent, so there is no need to
        :meth:`fly_to` the airport first.
        """
        _ = self._here
        airport = airport or self.takeoff_airport
        if airport is None:
            raise HyPlanValueError("land() needs an airport when the flight began in the air.")
        self.return_airport = airport
        return self

    # ------------------------------------------------------------------
    # Straight legs
    # ------------------------------------------------------------------

    def fly(
        self,
        *,
        distance: Quantity | None = None,
        duration: Quantity | None = None,
        altitude: Quantity | None = None,
        speed: Quantity | None = None,
        name: str | None = None,
    ) -> FlightBuilder:
        """Fly straight for a distance or a time.

        Args:
            distance: Ground distance to fly.
            duration: Time to fly.
            altitude: Altitude to end at, changing evenly along the leg;
                level by default.
            speed: True airspeed; defaults to the aircraft's cruise speed.
            name: Name for the waypoint at the end.
        """
        target = altitude if altitude is not None else self._altitude
        meters = self._leg_length(distance, duration, self._altitude, speed, end=target)
        kind = "level_leg"
        if self._differs(target):
            kind = "cruise_climb"
            lat, lon, _ = self._ahead(meters)
            self._check_rate(
                self._altitude, target,
                self._cruise_minutes(lat, lon, self._altitude, target, speed))
        self._straight(kind, meters, target, name=name, speed=speed)
        return self

    def fly_to(
        self,
        location: Waypoint | Airport | tuple[float, float],
        *,
        altitude: Quantity | None = None,
        speed: Quantity | None = None,
        level_change: str = "normal",
        name: str | None = None,
    ) -> FlightBuilder:
        """Turn toward a location and fly there.

        Args:
            location: ``(latitude, longitude)``, airport or waypoint.  Only a
                waypoint's position and name are used.
            altitude: Altitude to arrive at.  The aircraft climbs at the start
                of the leg, or descends at the end.
            speed: True airspeed for the level part.
            level_change: ``"normal"`` changes altitude at the aircraft's own
                rate.  ``"gradual"`` spreads the change evenly along the leg.
                ``"partial"`` is like normal, but a leg too short for the
                whole change gets as far toward *altitude* as it can.
            name: Name for the waypoint; defaults to the location's own.
        """
        if level_change not in _LEVEL_CHANGES:
            raise HyPlanValueError(f"level_change must be one of {', '.join(_LEVEL_CHANGES)}.")
        name = name or getattr(location, "name", None)
        lat, lon = _location(location)
        with _Undo(self):
            distance = self._turn_toward(lat, lon)
            target = altitude if altitude is not None else self._altitude
            kind = None
            if level_change == "partial" and self._differs(target):
                target = self._altitude_within(distance, target)
            if self._differs(target):
                if level_change == "gradual":
                    kind = "cruise_climb"
                    self._check_rate(
                        self._altitude, target,
                        self._cruise_minutes(lat, lon, self._altitude, target, speed))
                elif target > self._altitude:
                    change, needed = self._vertical(target)
                    if needed > distance + 1.0:
                        raise _no_room(needed, distance)
                    if distance - needed > 1.0:
                        self._straight(change, needed, target)
                else:
                    level = self._altitude
                    self._cruise_before_change(
                        distance, target,
                        lambda meters: self._straight("level_leg", meters, level, speed=speed))
            self._finish_leg(lat, lon, target, name=name, speed=speed, kind=kind)
        return self

    def fly_rhumb_to(
        self,
        location: Waypoint | Airport | tuple[float, float],
        *,
        altitude: Quantity | None = None,
        speed: Quantity | None = None,
        cruise_climb_rate: Quantity | None = None,
        max_altitude: Quantity | None = None,
        name: str | None = None,
    ) -> FlightBuilder:
        """Turn toward a location and fly there on a constant true bearing.

        The line is flown as short legs, each a great circle, that stay within
        a few hundred meters of it.  A climb or descent is a single great
        circle, so a long one strays further: a descent from 60,000 ft by
        about 1 km at 30 degrees latitude and several kilometers above 60.

        Args:
            location: ``(latitude, longitude)``, airport or waypoint, no
                nearer a pole than 85 degrees.
            altitude: Altitude to arrive at, as for :meth:`fly_to`.
            speed: True airspeed; defaults to the aircraft's cruise speed.
            cruise_climb_rate: Drift upward at this rate; level by default.
            max_altitude: Where a cruise climb levels off; defaults to the
                aircraft's service ceiling.  Needs ``cruise_climb_rate``.
            name: Name for the waypoint; defaults to the location's own.
        """
        name = name or getattr(location, "name", None)
        lat, lon = _location(location)
        if altitude is not None and cruise_climb_rate is not None:
            raise HyPlanValueError("Give either an altitude or a cruise climb rate.")
        if max_altitude is not None and cruise_climb_rate is None:
            raise HyPlanValueError("max_altitude needs a cruise_climb_rate.")
        with _Undo(self):
            # Room to turn onto the line, after any climb.
            highest = self._altitude if altitude is None else max(altitude, self._altitude)
            turning = 3.0 * self._radius(None, highest)
            change = 0.0 if altitude is None else (altitude - self._altitude).m_as(ureg.foot)
            if change > 1.0:
                assert altitude is not None
                start, here = _Undo(self), self._here
                first = _rhumb_points((here.latitude, here.longitude), (lat, lon))[0]
                self._turn_toward(*first)
                here = self._here
                away = _GEOD.inv(here.longitude, here.latitude, lon, lat)[2]
                if self._vertical(altitude)[1] > away - turning:
                    # Too near to climb first and then line up again.
                    start.restore()
                    return self.fly_to((lat, lon), altitude=altitude, speed=speed, name=name)
                self.climb(altitude)
            here = self._here
            points = _rhumb_points((here.latitude, here.longitude), (lat, lon))

            def far(point: tuple[float, float], other: Waypoint | tuple[float, float], m: float) -> bool:
                lat2, lon2 = other if isinstance(other, tuple) else (other.latitude, other.longitude)
                return float(_GEOD.inv(point[1], point[0], lon2, lat2)[2]) >= m

            # Leave room to turn onto the line, and to descend at the end.
            *between, end = points
            descending = 0.0
            if altitude is not None and change < -1.0 and between:
                # The wind that matters is the one along the end of the line.
                still = self.aircraft._descend(self._altitude, altitude)[1].m_as(ureg.meter)
                top = next((p for p in reversed(between) if far(p, end, still)), between[0])
                track = _GEOD.inv(top[1], top[0], end[1], end[0])[0]
                descending = 1.1 * self._vertical(altitude, (*top, track))[1]
            between = [
                p for p in between if far(p, here, turning) and far(p, end, descending)]
            for point in between:
                distance = self._turn_toward(*point)
                if cruise_climb_rate is None:
                    self._finish_leg(*point, self._altitude, name=None, speed=speed)
                else:
                    self._cruise_climb(
                        distance, cruise_climb_rate, max_altitude, speed, None, point)
            if cruise_climb_rate is None:
                self.fly_to(end, altitude=altitude, speed=speed, name=name)
            else:
                self._cruise_climb(
                    self._turn_toward(*end), cruise_climb_rate, max_altitude, speed, name, end)
        return self

    def follow(
        self, route: Sequence[tuple[float, float, Quantity]], *, speed: Quantity | None = None,
    ) -> FlightBuilder:
        """Fly straight from point to point along a published route.

        Use this for a departure or arrival procedure, whose points are too
        close together to turn onto each leg.  Corners are not rounded, and
        altitude changes evenly along each leg.  A leg steeper than the
        aircraft's own climb or descent takes the time of that climb or
        descent; one more than three times as steep raises an error, unless it
        changes altitude by 100 ft or less.
        If a point is at the current position it is skipped, whatever its
        altitude, and the next leg makes up the difference.

        Args:
            route: ``(latitude, longitude, altitude)`` of each point.
            speed: True airspeed; defaults to the aircraft's cruise speed.
        """
        with _Undo(self):
            for number, (lat, lon, altitude) in enumerate(route, 1):
                here, start = self._here, self._altitude
                bearing, _, distance = _GEOD.inv(here.longitude, here.latitude, lon, lat)
                if altitude.to(ureg.foot) > self.aircraft.service_ceiling:
                    raise HyPlanValueError(
                        f"Point {number} of the route is at {altitude.m_as(ureg.foot):.0f} ft, "
                        f"above the service ceiling of the {self.aircraft.aircraft_type}.")
                if distance < 1.0:
                    continue
                here.heading = float(bearing % 360.0)
                kind: str | None = "cruise_climb"
                if self._differs(altitude):
                    solve = self.aircraft._climb if altitude > start else self.aircraft._descend
                    # Compare slopes in still air, so that wind cannot rule out a procedure.
                    minutes, room = solve(start, altitude)
                    small = abs((altitude - start).m_as(ureg.foot)) <= 100.0
                    if not small and room.m_as(ureg.meter) > _STEEPEST_ROUTE * distance:
                        raise HyPlanValueError(
                            f"The {self.aircraft.aircraft_type} cannot reach point {number} of "
                            f"the route: {start.m_as(ureg.foot):.0f} to "
                            f"{altitude.m_as(ureg.foot):.0f} ft needs about "
                            f"{room.m_as(ureg.nautical_mile):.1f} nmi, but the leg is only "
                            f"{distance / 1852:.1f} nmi long.")
                    flown = self._cruise_minutes(lat, lon, start, altitude, speed)
                    if minutes.m_as(ureg.minute) > flown or self._vertical(altitude)[1] > distance:
                        kind = None  # an ordinary climb or descent
                self._finish_leg(lat, lon, altitude, name=None, speed=speed, kind=kind)
        return self

    def cruise_climb(
        self,
        *,
        distance: Quantity | None = None,
        duration: Quantity | None = None,
        rate: Quantity | None = None,
        max_altitude: Quantity | None = None,
        speed: Quantity | None = None,
        name: str | None = None,
    ) -> FlightBuilder:
        """Fly straight for a distance or a time, drifting upward as fuel burns.

        The climb rate is constant.  If the aircraft reaches ``max_altitude``
        it levels off for the rest of the leg.

        Args:
            distance: Ground distance to fly.
            duration: Time to fly.
            rate: Climb rate; defaults to ``aircraft.cruise_climb_rate``.
            max_altitude: Defaults to the aircraft's service ceiling, and
                cannot be above it.
            speed: True airspeed; defaults to the aircraft's cruise speed.
            name: Name for the waypoint at the end.
        """
        meters = self._leg_length(distance, duration, self._altitude, speed)
        with _Undo(self) as start:
            self._cruise_climb(meters, rate, max_altitude, speed, name, None)
            for _ in range(10 if duration is not None else 0):
                # The speed changes on the way up, so adjust the distance.
                assert duration is not None
                ratio = duration.m_as(ureg.minute) / (self._minutes - start.minutes)
                if abs(ratio - 1.0) < 1e-6:
                    break
                meters *= ratio
                start.restore()
                self._cruise_climb(meters, rate, max_altitude, speed, name, None)
        return self

    def cruise_climb_to(
        self,
        location: Waypoint | Airport | tuple[float, float],
        *,
        rate: Quantity | None = None,
        max_altitude: Quantity | None = None,
        arrive_at: Quantity | None = None,
        speed: Quantity | None = None,
        name: str | None = None,
    ) -> FlightBuilder:
        """Turn toward a location and fly there, drifting upward as fuel burns.

        See :meth:`cruise_climb` for ``rate`` and ``max_altitude``.  With
        ``arrive_at`` the aircraft climbs or descends at the end of the leg,
        to reach the location at that altitude.
        """
        name = name or getattr(location, "name", None)
        lat, lon = _location(location)
        with _Undo(self):
            distance = self._turn_toward(lat, lon)
            if arrive_at is not None and self._cruise_before_change(
                distance, arrive_at,
                lambda meters: self._cruise_climb(
                    meters, rate, max_altitude, speed, None, None)):
                self._finish_leg(lat, lon, arrive_at, name=name, speed=speed)
            else:
                self._cruise_climb(distance, rate, max_altitude, speed, name, (lat, lon))
        return self

    def _cruise_climb(
        self, distance: float, rate: Quantity | None, max_altitude: Quantity | None,
        speed: Quantity | None, name: str | None, target: tuple[float, float] | None,
    ) -> None:
        rate = rate if rate is not None else self.aircraft.cruise_climb_rate
        if rate is None:
            raise HyPlanValueError(
                f"{self.aircraft.aircraft_type} has no cruise_climb_rate; pass rate=.")
        climb_mps = rate.m_as("meter/second")
        if climb_mps <= 0:
            raise HyPlanValueError("The cruise climb rate must be positive.")
        ceiling = self.aircraft.service_ceiling
        top = max_altitude if max_altitude is not None else ceiling
        if (top - ceiling).m_as(ureg.foot) > 1.0:
            raise HyPlanValueError(
                f"The maximum altitude is above the service ceiling of the "
                f"{self.aircraft.aircraft_type}, {ceiling.m_as(ureg.foot):.0f} ft.")
        start_m, top_m = self._altitude.m_as(ureg.meter), top.m_as(ureg.meter)
        if start_m > top_m + 0.5:
            raise HyPlanValueError("The aircraft is already above the maximum altitude.")

        # Speed depends on altitude, so settle the two together.
        def climb_over(meters: float) -> float:
            lat, lon, _ = self._ahead(meters)
            gain = 0.0
            for _ in range(4):
                end = min(start_m + gain, top_m) * ureg.meter
                gain = climb_mps * 60.0 * self._cruise_minutes(
                    lat, lon, self._altitude, end, speed)
            return gain

        gain = climb_over(distance)
        climb_distance = distance
        if start_m + gain > top_m:
            for _ in range(4):
                climb_distance *= (top_m - start_m) / climb_over(climb_distance) \
                    if climb_distance > 0 else 0.0
            gain = top_m - start_m
        altitude = (start_m + gain) * ureg.meter
        level = distance - climb_distance
        if gain > 0.3:
            self._check_rate(self._altitude, altitude, gain / climb_mps / 60.0)
        if climb_distance > 1.0:
            if level <= 1.0 and target is not None:
                self._finish_leg(*target, altitude, name=name, speed=speed, kind="cruise_climb")
                return
            self._straight(
                "cruise_climb", climb_distance, altitude,
                name=name if level <= 1.0 else None, speed=speed)
        if level > 1.0:
            if target is not None:
                self._finish_leg(*target, altitude, name=name, speed=speed)
            else:
                self._straight("level_leg", level, altitude, name=name, speed=speed)

    # ------------------------------------------------------------------
    # Climbs and descents
    # ------------------------------------------------------------------

    def climb(
        self, altitude: Quantity | None = None, *,
        duration: Quantity | None = None, rate: Quantity | None = None,
        name: str | None = None,
    ) -> FlightBuilder:
        """Climb straight ahead to an altitude, or for a time.

        ``rate`` is a steady vertical speed, no faster than the aircraft's own
        average over the same change, which is the default.
        """
        return self._change_altitude(altitude, duration, True, name, rate)

    def descend(
        self, altitude: Quantity | None = None, *,
        duration: Quantity | None = None, rate: Quantity | None = None,
        name: str | None = None,
    ) -> FlightBuilder:
        """Descend straight ahead to an altitude, or for a time.

        ``rate`` is a steady vertical speed, no faster than the aircraft's own
        average over the same change, which is the default.
        """
        return self._change_altitude(altitude, duration, False, name, rate)

    def _change_altitude(
        self, altitude: Quantity | None, duration: Quantity | None, up: bool,
        name: str | None, rate: Quantity | None,
    ) -> FlightBuilder:
        if (altitude is None) == (duration is None):
            raise HyPlanValueError("Give either an altitude or a duration.")
        if altitude is None:
            assert duration is not None
            if rate is None:
                altitude = self._altitude_after(duration, up)
            else:
                altitude = self._altitude + (1.0 if up else -1.0) * (rate * duration).to(ureg.foot)
        if (altitude > self._altitude) != up or altitude == self._altitude:
            raise HyPlanValueError(
                f"Cannot {'climb' if up else 'descend'} from "
                f"{self._altitude.m_as(ureg.foot):.0f} ft to {altitude.m_as(ureg.foot):.0f} ft.")
        if rate is None:
            kind, distance = self._vertical(altitude)
        else:
            minutes = abs((altitude - self._altitude).m_as(ureg.foot)) / _positive(
                rate, ureg.foot / ureg.minute, "rate")
            self._check_rate(self._altitude, altitude, minutes)
            kind = "cruise_climb"
            distance = self._leg_length(
                None, minutes * ureg.minute, self._altitude, None, end=altitude)
        self._straight(kind, distance, altitude, name=name)
        return self

    def _altitude_within(self, distance_m: float, target: Quantity) -> Quantity:
        """The altitude nearest *target* that can be reached in a distance."""
        if self._vertical(target)[1] <= distance_m:
            return target
        near, far = self._altitude.m_as(ureg.foot), target.m_as(ureg.foot)
        for _ in range(25):
            middle = (near + far) / 2.0
            if self._vertical(middle * ureg.foot)[1] <= distance_m:
                near = middle
            else:
                far = middle
        return near * ureg.foot

    def _turning_altitude(self, angle: float, radius_m: float, vertical: str | None) -> Quantity:
        """Altitude at the end of a turn flown level, climbing or descending."""
        here = self._altitude
        if vertical is None:
            return here
        if vertical not in ("climb", "descend"):
            raise HyPlanValueError('vertical must be "climb", "descend" or None.')
        speed = self.aircraft.cruise_speed_at(here).m_as("meter/second")
        seconds = math.radians(abs(angle)) * radius_m / speed
        try:
            return self._altitude_after(seconds * ureg.second, vertical == "climb")
        except HyPlanValueError:  # levels off at the top, or at sea level
            return self.aircraft.service_ceiling if vertical == "climb" else 0.0 * ureg.foot

    def _altitude_after(self, duration: Quantity, up: bool) -> Quantity:
        minutes = _positive(duration, ureg.minute, "duration")
        solve = self.aircraft._climb if up else self.aircraft._descend
        start = self._altitude.m_as(ureg.foot)
        limit = self.aircraft.service_ceiling.m_as(ureg.foot) if up else 0.0

        def taken(feet: float) -> float:
            return float(solve(start * ureg.foot, feet * ureg.foot)[0].m_as(ureg.minute))

        if (limit <= start if up else limit >= start) or taken(limit) < minutes:
            raise HyPlanValueError(
                f"The aircraft reaches {limit:.0f} ft before {minutes:.1f} minutes are up.")
        near, far = start, limit
        for _ in range(40):
            middle = (near + far) / 2.0
            if taken(middle) < minutes:
                near = middle
            else:
                far = middle
        return far * ureg.foot

    # ------------------------------------------------------------------
    # Turns
    # ------------------------------------------------------------------

    def turn(
        self, angle: float, *, radius: Quantity | None = None,
        vertical: str | None = None, name: str | None = None,
    ) -> FlightBuilder:
        """Turn by *angle* degrees: positive is right, negative is left.

        ``radius`` defaults to the tightest turn at the aircraft's cruise bank
        angle.  ``vertical`` is ``"climb"`` or ``"descend"`` to change altitude
        during the turn.
        """
        if not 0 < abs(angle) <= 360:
            raise HyPlanValueError("A turn must be between 0 and 360 degrees.")
        with _Undo(self):
            meters = self._radius(radius)
            self._arc(angle, meters, self._turning_altitude(angle, meters, vertical), name)
        return self

    def turn_to(
        self, heading: float, *, direction: str | None = None,
        radius: Quantity | None = None, vertical: str | None = None, name: str | None = None,
    ) -> FlightBuilder:
        """Turn to a true heading, the shorter way unless *direction* is given.

        Args:
            heading: New true heading, in degrees.
            direction: ``"left"`` or ``"right"``.
            radius: As in :meth:`turn`.
            vertical: As in :meth:`turn`.
            name: Name for the waypoint at the end.
        """
        change = heading - self._here.heading
        if direction is None:
            angle = (change + 180.0) % 360.0 - 180.0
        else:
            side = _side(direction)
            angle = side * ((side * change) % 360.0)
        if min(abs(angle), 360.0 - abs(angle)) < 1e-6:
            return self
        return self.turn(angle, radius=radius, vertical=vertical, name=name)

    def turn_toward(
        self, location: Waypoint | Airport | tuple[float, float], *,
        direction: str | None = None, radius: Quantity | None = None,
        vertical: str | None = None,
    ) -> FlightBuilder:
        """Turn until *location* is straight ahead; see :meth:`turn_to`."""
        with _Undo(self):
            self._turn_toward(
                *_location(location), direction=direction, radius=radius, vertical=vertical)
        return self

    def circle(
        self, turns: float = 1.0, *, radius: Quantity | None = None,
        direction: str = "right", climb_rate: Quantity | None = None,
        name: str | None = None,
    ) -> FlightBuilder:
        """Fly *turns* circles (fractions allowed).

        They are level unless ``climb_rate`` gives a slow cruise climb, which
        stops at the aircraft's service ceiling.
        """
        if turns <= 0:
            raise HyPlanValueError("The number of turns must be positive.")
        if climb_rate is not None and climb_rate.m_as(ureg.foot / ureg.minute) < 0:
            raise HyPlanValueError("The climb rate of a circle cannot be negative; use spiral().")
        with _Undo(self):
            meters, start, before = self._radius(radius), self._altitude, self._minutes
            top = start
            if climb_rate is not None:
                speed = self.aircraft.cruise_speed_at(top)
                gain = climb_rate * (2.0 * math.pi * turns * meters * ureg.meter / speed)
                top = max(top, min(top + gain.to(ureg.foot), self.aircraft.service_ceiling))
            self._arc(_side(direction) * 360.0 * turns, meters, top, name)
            if top > start:
                self._check_rate(start, top, self._minutes - before)
        return self

    def spiral(
        self, altitude: Quantity, *, radius: Quantity | None = None,
        direction: str = "right", name: str | None = None,
    ) -> FlightBuilder:
        """Spiral up or down to *altitude* in complete turns.

        Uses the fewest whole turns that the aircraft's climb or descent
        profile allows, so it ends over the same point on the same heading.
        """
        start = self._altitude
        if altitude == start:
            raise HyPlanValueError("The aircraft is already at that altitude.")
        radius_m = self._radius(radius, max(start, altitude))
        solve = self.aircraft._climb if altitude > start else self.aircraft._descend
        seconds = solve(start, altitude)[0].m_as(ureg.second)
        speed = self.aircraft.cruise_speed_at((start + altitude) / 2.0).m_as("meter/second")
        turns = math.ceil(seconds * speed / (2.0 * math.pi * radius_m) - 1e-9)
        with _Undo(self):
            self._arc(_side(direction) * 360.0 * max(1, turns), radius_m, altitude, name)
        return self

    def hold(self, duration: Quantity) -> FlightBuilder:
        """Hold at the current position for *duration*."""
        seconds = _positive(duration, ureg.second, "duration")
        here = self._here
        if here.delay is not None:
            seconds += here.delay.m_as(ureg.second)
        here.delay = seconds * ureg.second
        self._minutes += duration.m_as(ureg.minute)
        return self

    def _radius(self, radius: Quantity | None, altitude: Quantity | None = None) -> float:
        speed = self.aircraft.cruise_speed_at(
            altitude if altitude is not None else self._altitude).m_as("meter/second")
        bank = math.radians(self.aircraft.turn_model.bank_by_phase.for_phase("cruise"))
        tightest = float(speed**2 / (_GRAVITY_MS2 * math.tan(bank)))
        if radius is None:
            return tightest
        meters = _positive(radius, ureg.meter, "radius")
        if meters < tightest * 0.999:
            raise HyPlanValueError(
                f"The {self.aircraft.aircraft_type} needs a radius of at least "
                f"{tightest / 1000:.1f} km at this altitude.")
        return meters

    def _arc(
        self, angle: float, radius_m: float, altitude: Quantity, name: str | None,
        pieces: int = 1,
    ) -> None:
        """Turn in pieces of at most 180 degrees, changing altitude evenly."""
        here, start = self._here, self._altitude
        ends = _arc_ends(here.latitude, here.longitude, here.heading, radius_m, angle, pieces)
        for i, (lat, lon, heading) in enumerate(ends, 1):
            self._leg(
                "turn_arc", lat, lon, heading,
                start + (altitude - start) * (i / len(ends)),
                name=name if i == len(ends) else None)

    def _turn_toward(
        self, lat: float, lon: float, *, direction: str | None = None,
        radius: Quantity | None = None, vertical: str | None = None,
    ) -> float:
        """Turn until the location is dead ahead; return its distance in meters."""
        here = self._here
        bearing, _, distance = _GEOD.inv(here.longitude, here.latitude, lon, lat)
        angle = (bearing - here.heading + 180.0) % 360.0 - 180.0
        if distance < 1.0:
            raise HyPlanValueError("The aircraft is already at that location.")
        if abs(angle) >= _MIN_TURN_DEG:
            meters = self._radius(radius)
            side = _side(direction) if direction is not None else 1.0 if angle > 0 else -1.0
            center_lon, center_lat, _ = _GEOD.fwd(
                here.longitude, here.latitude, here.heading + 90.0 * side, meters)
            if _GEOD.inv(center_lon, center_lat, lon, lat)[2] <= meters * 1.001:
                raise HyPlanValueError(
                    "The location is inside the aircraft's turning circle; "
                    "fly further away before turning toward it.")
            # Turning moves the aircraft, which changes the bearing.
            pieces = 1
            for _ in range(200):
                ends = _arc_ends(
                    here.latitude, here.longitude, here.heading, meters, angle, pieces)
                pieces = len(ends)  # never fewer again, so that this settles
                end_lat, end_lon, _ = ends[-1]
                bearing, _, distance = _GEOD.inv(end_lon, end_lat, lon, lat)
                new = side * ((side * (bearing - here.heading)) % 360.0)
                done = abs(new - angle) < 1e-7
                angle = new
                if done:
                    break
            self._arc(
                angle, meters, self._turning_altitude(angle, meters, vertical), None, pieces)
            here = self._here
        bearing, _, distance = _GEOD.inv(here.longitude, here.latitude, lon, lat)
        here.heading = float(bearing % 360.0)
        return float(distance)

    def _finish_leg(
        self, lat: float, lon: float, altitude: Quantity, *, name: str | None,
        speed: Quantity | None, kind: str | None = None,
    ) -> None:
        """Fly from here to exactly this location."""
        here = self._here
        _, back, _ = _GEOD.inv(here.longitude, here.latitude, lon, lat)
        if kind is None:
            change = (altitude - self._altitude).m_as(ureg.foot)
            kind = "level_leg" if abs(change) <= 1.0 else (
                "climb_leg" if change > 0 else "descent_leg")
        self._leg(
            kind, lat, lon, (back + 180.0) % 360.0, altitude, name=name,
            speed=speed if kind in ("level_leg", "cruise_climb") else None)

    def _leg_length(
        self, distance: Quantity | None, duration: Quantity | None,
        altitude: Quantity, speed: Quantity | None, end: Quantity | None = None,
    ) -> float:
        """Length (m) of a leg at *altitude*, or from there to *end*."""
        if (distance is None) == (duration is None):
            raise HyPlanValueError("Give either a distance or a duration.")
        if distance is not None:
            return _positive(distance, ureg.meter, "distance")
        assert duration is not None
        minutes = _positive(duration, ureg.minute, "duration")
        end = end if end is not None else altitude
        tas = speed if speed is not None else self.aircraft.cruise_speed_at(altitude)
        meters = minutes * 60.0 * float(tas.m_as("meter/second"))
        for _ in range(20):  # the wind along the track changes with the length
            meters = min(meters, _LONGEST_LEG_M)
            lat, lon, _ = self._ahead(meters)
            ratio = minutes / self._cruise_minutes(lat, lon, altitude, end, speed)
            meters *= ratio
            if abs(ratio - 1.0) < 1e-7:
                break
        if meters > _LONGEST_LEG_M:
            raise HyPlanValueError(
                "The leg would go more than halfway around the world; use a shorter duration.")
        return meters

    # ------------------------------------------------------------------
    # Flight lines and patterns
    # ------------------------------------------------------------------

    def add(self, item: FlightLine | Pattern) -> FlightBuilder:
        """Fly an existing flight line or pattern, then continue past its end.

        The aircraft takes the shortest flyable path to its start, and runs on
        a short way past its end.
        """
        # Fly the run-out straight, without a Dubins path, by tagging the end.
        item = copy.deepcopy(item)
        if isinstance(item, FlightLine):
            last = item.waypoint2
        elif item.is_line_based:
            last = list(item.lines.values())[-1].waypoint2
        else:
            last = item.exit_waypoint
        last.segment_type, last.speed = "level_leg", None
        if last.altitude_msl is None:
            raise HyPlanValueError("The flight line or pattern needs an altitude.")
        lon, lat, back = _GEOD.fwd(
            last.longitude, last.latitude, last.heading, (_RUN_OUT_NMI + 1.0) * 1852.0)
        here = self._here
        anchor = Waypoint(
            lat, lon, float((back + 180.0) % 360.0), altitude_msl=last.altitude_msl)
        start = copy.copy(here)
        start.delay = None
        leg = compute_flight_plan(
            self.aircraft, [start, item, anchor], start_offset=_RUN_IN_NMI,
            end_offset=_RUN_OUT_NMI, takeoff_time=self._time(), validate=False,
            **self._wind)  # type: ignore[arg-type]
        anchor.name = self._name(None)
        self._minutes += float(leg["time_to_segment"].sum())
        self._items += [item, anchor]
        return self

    # ------------------------------------------------------------------
    # Result
    # ------------------------------------------------------------------

    def plan(self, **kwargs: bool | int | str) -> gpd.GeoDataFrame:
        """Compute the flight plan.

        Keyword arguments (``n_samples``, ``validate``, ``wind_sampling``) go
        to :func:`~hyplan.planning.compute_flight_plan`.
        """
        first = self._items[0] if self._items else None
        waiting = isinstance(first, Waypoint) and first.delay is not None \
            and first.delay.magnitude > 0
        if not self._items or (
                len(self._items) == 1 and not waiting and self.return_airport is None):
            raise HyPlanValueError("The flight has no maneuvers yet.")
        return compute_flight_plan(
            self.aircraft, self.sequence,
            return_airport=self.return_airport,
            start_offset=_RUN_IN_NMI, end_offset=_RUN_OUT_NMI,
            takeoff_time=self.takeoff_time,
            **self._wind, **kwargs)  # type: ignore[arg-type]


_LEVEL_CHANGES = ("normal", "gradual", "partial")


class _Undo:
    """The builder's state, to go back to if a multi-step maneuver fails partway."""

    def __init__(self, builder: FlightBuilder):
        self.builder = builder
        self.items = list(builder._items)
        self.last = copy.copy(builder._here)
        self.minutes, self.count = builder._minutes, builder._count

    def restore(self) -> None:
        self.builder._items = [*self.items[:-1], copy.copy(self.last)]
        self.builder._minutes, self.builder._count = self.minutes, self.count

    def __enter__(self) -> _Undo:
        return self

    def __exit__(self, kind: type[BaseException] | None, *_: object) -> None:
        if kind is not None:
            self.restore()


def _no_room(needed_m: float, distance_m: float) -> HyPlanValueError:
    return HyPlanValueError(
        f"Changing altitude needs {needed_m / 1852:.0f} nmi, but the "
        f"location is only {distance_m / 1852:.0f} nmi away.")


def _arc_ends(
    lat: float, lon: float, heading: float, radius_m: float, angle: float, pieces: int = 1,
) -> list[tuple[float, float, float]]:
    """Latitude, longitude and heading at the end of each arc of a turn.

    Each arc is at most 180 degrees.  True north shifts as the aircraft moves
    east or west, so headings between arcs follow the circle on the ground;
    whole circles then close.  Other turns end on the heading asked for.
    """
    pieces = max(pieces, math.ceil(abs(angle) / 180.0 - 1e-9))
    step = angle / pieces
    whole = abs(angle) > 1.0 and abs(math.remainder(angle, 360.0)) < 1e-6
    last = (heading + angle) % 360.0
    ends = []
    for i in range(1, pieces + 1):
        if i == pieces and not whole:
            step += math.remainder(last - heading - step, 360.0)
        end_lat, end_lon = arc_end(lat, lon, heading, radius_m, step)
        back = _GEOD.inv(lon, lat, end_lon, end_lat)[1]
        lat, lon = end_lat, end_lon
        heading = last if i == pieces else float((back + 180.0 + step / 2.0) % 360.0)
        ends.append((lat, lon, heading))
    return ends


def _location(location: Waypoint | Airport | tuple[float, float]) -> tuple[float, float]:
    if isinstance(location, tuple):
        return float(location[0]), float(location[1])
    return float(location.latitude), float(location.longitude)


def _rhumb_points(
    start: tuple[float, float], end: tuple[float, float], step_m: float = 100_000.0,
) -> list[tuple[float, float]]:
    """Points along the constant-bearing line from *start*, ending at *end*."""
    if max(abs(start[0]), abs(end[0])) > 85.0:
        raise HyPlanValueError("Constant-bearing legs must stay below 85 degrees latitude.")

    def stretched(lat: float) -> float:
        """Latitude on a Mercator map (WGS84), where these lines are straight."""
        e, sine = math.sqrt(_GEOD.es), math.sin(math.radians(lat))
        return math.atanh(sine) - e * math.atanh(e * sine)

    # Meridians close in toward the poles, so the same step strays further.
    step_m /= math.sqrt(max(1.0, math.tan(math.radians(max(abs(start[0]), abs(end[0]))))))
    dlon = (end[1] - start[1] + 180.0) % 360.0 - 180.0
    y0, y1 = stretched(start[0]), stretched(end[0])
    n = max(1, math.ceil(_GEOD.inv(start[1], start[0], end[1], end[0])[2] / step_m))
    points = []
    for i in range(1, n):
        lat = start[0] + (end[0] - start[0]) * i / n
        share = (stretched(lat) - y0) / (y1 - y0) if abs(y1 - y0) > 1e-9 else i / n
        points.append((lat, (start[1] + dlon * share + 180.0) % 360.0 - 180.0))
    return [*points, end]


def _positive(value: Quantity, unit: object, label: str) -> float:
    number = float(value.m_as(unit))
    if not number > 0:
        raise HyPlanValueError(f"The {label} must be positive.")
    return number


def _side(direction: str) -> float:
    if direction not in ("left", "right"):
        raise HyPlanValueError(f"direction must be 'left' or 'right', got {direction!r}.")
    return 1.0 if direction == "right" else -1.0
