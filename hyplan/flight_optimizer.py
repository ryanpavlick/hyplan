"""Graph-based visit-item ordering and multi-day scheduling.

Builds a weighted directed graph where nodes are visit-item endpoints and
airports, and edge weights are transit times computed from aircraft
performance. :func:`greedy_optimize` traverses this graph with a
nearest-neighbour heuristic, respecting endurance limits, daily flight-time
caps, and refueling constraints to produce a feasible multi-day schedule.

Visit items may be free-standing :class:`~hyplan.flight_line.FlightLine`
objects, atomic :class:`~hyplan.pattern.Pattern` objects, or bare
:class:`~hyplan.waypoint.Waypoint` objects with optional loiter delay.
"""

from __future__ import annotations

import datetime
import itertools
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import networkx as nx
import pymap3d.vincenty
from pint import Quantity

from ._route_search import (
    Limits,
    Schedule,
    _require_ortools,
    day_hours,
    find_violations,
    item_key,
    reorder_sorties,
    schedule_hours,
    solve_schedule,
    sortie_hours,
    sortie_items,
)
from .aircraft import Aircraft
from .airports import Airport
from .exceptions import HyPlanRuntimeError, HyPlanValueError
from .flight_line import FlightLine
from .geometry import geodesic_midpoint
from .pattern import Pattern
from .planning.engine import _validate_wind_args, compute_flight_plan
from .planning.segments import _direct_segment_record
from .planning.validation import log_plan_issues
from .units import ureg
from .waypoint import Waypoint
from .winds.utils import _resolve_wind_uv

if TYPE_CHECKING:
    import geopandas as gpd

    from .winds import WindField

logger = logging.getLogger(__name__)

__all__ = [
    "Sortie",
    "build_graph",
    "greedy_optimize",
    "optimize_route",
    "plan_sorties",
]


_DEFAULT_DAILY_HOURS = 8.0


@dataclass
class Sortie:
    """One flight, takeoff to landing, within an optimized schedule.

    Attributes:
        number: 1-based position in the whole mission.
        day: 1-based flight day.
        takeoff_airport: Departure airport.
        return_airport: Landing airport, or ``None`` if the optimizer found
            no route to one (see the result's ``"issues"``).
        flight_sequence: Items to fly, in order.  Pass to
            :func:`~hyplan.planning.compute_flight_plan`.
        estimated_time: Estimated flight time in hours, including
            ``takeoff_landing_overhead``.
        is_ferry: True for an airport-to-airport flight with no data
            collection; ``flight_sequence`` is then one cruise waypoint.
    """

    number: int
    day: int
    takeoff_airport: Airport
    return_airport: Airport | None
    flight_sequence: list[FlightLine | Pattern | Waypoint]
    estimated_time: float
    is_ferry: bool = False


class _LegEnd(NamedTuple):
    """One end of a leg: the waypoint, plus whether the planner sees it as a
    bare :class:`Waypoint` (so its speed override and segment type apply)
    rather than as the end of a :class:`FlightLine`."""

    wp: Waypoint
    is_waypoint: bool


@dataclass(frozen=True)
class _CostModel:
    """Times legs the way :func:`~hyplan.planning.compute_flight_plan` does.

    Uses the same run-in / run-out offsets, wind treatment and performance
    calls as the planner, so a schedule's feasibility checks match the plan
    computed from it.  Gridded winds are sampled at ``takeoff_time`` for every
    leg, because the time each leg is flown isn't known until it is ordered.
    All times are in hours.
    """

    aircraft: Aircraft
    start_offset: float = 5
    end_offset: float = 1
    wind_speed: Quantity | None = None
    wind_direction: float | None = None
    wind_source: WindField | None = None
    takeoff_time: datetime.datetime | None = None

    def planner_kwargs(self) -> dict[str, Any]:
        """Keyword arguments that make the planner use the same assumptions."""
        return {
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
            "wind_speed": self.wind_speed,
            "wind_direction": self.wind_direction,
            "wind_source": self.wind_source,
            "takeoff_time": self.takeoff_time,
        }

    def _wind(self, start: Any, end: Any, altitude: Any) -> tuple[float, float] | None:
        if self.wind_source is None and self.wind_speed is None:
            return None
        lat, lon = geodesic_midpoint(
            start.latitude, start.longitude, end.latitude, end.longitude)
        return _resolve_wind_uv(
            lat, lon, altitude, self.takeoff_time,
            self.wind_source, self.wind_speed, self.wind_direction,
        )

    def extended(self, line: FlightLine) -> FlightLine:
        """The line as flown, with run-in and run-out added."""
        return line.offset_along(
            ureg.Quantity(-self.start_offset, "nautical_mile"),
            ureg.Quantity(self.end_offset, "nautical_mile"),
        )

    def departure(self, airport: Airport, wp: Waypoint) -> float:
        """Takeoff, climb and cruise from an airport to a waypoint."""
        info = self.aircraft.time_to_takeoff(
            airport, wp, wind=self._wind(airport, wp, wp.altitude_msl))
        return float(info["total_time"].m_as(ureg.hour))

    def arrival(self, wp: Waypoint, airport: Airport) -> float:
        """Cruise, descent and approach from a waypoint to an airport."""
        info = self.aircraft.time_to_return(
            wp, airport, wind=self._wind(wp, airport, wp.altitude_msl))
        return float(info["total_time"].m_as(ureg.hour))

    def transit(self, start: _LegEnd, end: _LegEnd) -> float:
        """Transit between two visit items."""
        a, b = start.wp, end.wp
        if (
            start.is_waypoint and end.is_waypoint
            and a.segment_type == "pattern"
            and b.segment_type in ("pattern", "pattern_turn")
        ):
            # The planner joins adjacent pattern waypoints directly.
            record = _direct_segment_record(
                a, b, self.aircraft, a.segment_type,
                wind_speed=self.wind_speed, wind_direction=self.wind_direction,
                wind_source=self.wind_source, segment_time=self.takeoff_time,
            )
            return float(record["time_to_segment"]) / 60.0
        info = self.aircraft.time_to_cruise(
            a, b,
            true_air_speed=a.speed if start.is_waypoint else None,
            wind=self._wind(a, b, b.altitude_msl),
        )
        return float(info["total_time"].m_as(ureg.hour))

    def ferry(self, start: Airport, end: Airport) -> float:
        """Flight between two airports with no data collection."""
        wp = _ferry_waypoint(self.aircraft, start, end)
        return self.departure(start, wp) + self.arrival(wp, end)

    def internal(self, item: FlightLine | Pattern | Waypoint) -> float:
        """Time to fly an item itself, by planning it in isolation."""
        if isinstance(item, Waypoint):
            return 0.0 if item.delay is None else float(item.delay.m_as(ureg.hour))
        if isinstance(item, Pattern):
            elements = item.elements()
            if not elements:
                return 0.0
            if len(elements) == 1 and isinstance(elements[0], Waypoint):
                # A lone waypoint has no segments to plan, only its loiter.
                return self.internal(elements[0])
        plan = compute_flight_plan(
            self.aircraft, [item], validate=False, **self.planner_kwargs())
        return float(plan["time_to_segment"].sum()) / 60.0


def _ferry_waypoint(aircraft: Aircraft, start: Airport, end: Airport) -> Waypoint:
    """Mid-route cruise waypoint for an airport-to-airport ferry flight.

    Cruise altitude scales with distance (150 ft per nautical mile, at least
    3,000 ft above the higher airport), capped at 80% of the service ceiling.
    """
    dist_m, _ = pymap3d.vincenty.vdist(
        start.latitude, start.longitude, end.latitude, end.longitude)
    lat, lon = geodesic_midpoint(
        start.latitude, start.longitude, end.latitude, end.longitude)
    _, course = pymap3d.vincenty.vdist(lat, lon, end.latitude, end.longitude)
    field_ft = max(start.elevation.m_as(ureg.foot), end.elevation.m_as(ureg.foot))
    altitude_ft = min(
        field_ft + max(3000.0, 150.0 * float(dist_m) / 1852.0),
        0.8 * aircraft.service_ceiling.m_as(ureg.foot),
    )
    return Waypoint(
        latitude=lat, longitude=lon, heading=float(course),
        altitude_msl=ureg.Quantity(altitude_ft, "foot"),
        name=f"Ferry {start.icao_code} to {end.icao_code}",
    )


def _item_leg_ends(
    costs: _CostModel, item: FlightLine | Pattern | Waypoint
) -> tuple[dict[str, _LegEnd], dict[str, _LegEnd]]:
    """Return ``(arrivals, departures)`` leg ends keyed by node endpoint.

    ``arrivals["end"]`` is where (and on what heading) the aircraft must arrive
    to enter the item at its ``_end`` node; ``departures["start"]`` is how it
    leaves from ``_start``.  For a FlightLine those two describe a reversed
    pass, so they face the other way and have the run-in on the other side.
    """
    if isinstance(item, FlightLine):
        fwd, rev = costs.extended(item), costs.extended(item.reverse())
        return (
            {"start": _LegEnd(fwd.waypoint1, False), "end": _LegEnd(rev.waypoint1, False)},
            {"start": _LegEnd(rev.waypoint2, False), "end": _LegEnd(fwd.waypoint2, False)},
        )
    if isinstance(item, Waypoint):
        ends = {"start": _LegEnd(item, True), "end": _LegEnd(item, True)}
    elif item.is_line_based:
        lines = list(item.lines.values())
        ends = {
            "start": _LegEnd(costs.extended(lines[0]).waypoint1, False),
            "end": _LegEnd(costs.extended(lines[-1]).waypoint2, False),
        }
    else:
        ends = {
            "start": _LegEnd(item.entry_waypoint, True),
            "end": _LegEnd(item.exit_waypoint, True),
        }
    # Direction-locked: only entry at _start and exit at _end are ever used.
    return ends, ends


def _item_supports_reverse(item: FlightLine | Pattern | Waypoint) -> bool:
    """Whether this visit item can be traversed exit -> entry as well as forward.

    FlightLines can be flown in either direction; Patterns are atomic and
    direction-locked (entry -> exit only) in this release. Bare Waypoints
    have entry == exit, so reversal is structurally meaningless and they
    behave like direction-locked Patterns in the graph.
    """
    return isinstance(item, FlightLine)


def _item_line_count(item: FlightLine | Pattern | Waypoint) -> int:
    """Number of actual flight-line legs contributed by a visit item.

    Used for the backward-compatible ``lines_covered`` summary in
    :func:`greedy_optimize` results. A line-based Pattern contributes one
    line per internal leg; a waypoint-based Pattern and a bare Waypoint
    contribute zero (no along-line data collection).
    """
    if isinstance(item, Pattern):
        if item.is_line_based:
            return len(item.lines)
        return 0
    if isinstance(item, Waypoint):
        return 0
    return 1


def _item_skipped_line_keys(item: FlightLine | Pattern | Waypoint, key: str) -> list[str]:
    """Stable line-leg identifiers for an item that the optimizer skipped.

    Used to expand the per-item ``items_skipped`` list into the line-leg
    granularity historically reported by ``lines_skipped``. The returned
    keys are namespaced under the item's optimizer key so they remain
    unique across the result.

    - FlightLine: ``[key]``
    - Line-based Pattern: ``[f"{key}:{line_id}", ...]`` for each internal leg
    - Waypoint-based Pattern: ``[]`` (no along-line collection)
    - Bare Waypoint: ``[]`` (no along-line collection)
    """
    if isinstance(item, Pattern):
        if item.is_line_based:
            return [f"{key}:{line_id}" for line_id in item.line_ids]
        return []
    if isinstance(item, Waypoint):
        return []
    return [key]


def _item_base_key(item: FlightLine | Pattern | Waypoint, fallback_index: int) -> str:
    """Derive a stable graph-node base key for a visit item.

    FlightLine -> ``site_name``; Pattern -> ``pattern_id`` or ``name``;
    bare Waypoint -> ``name``. Falls back to a positional key if no
    user-supplied identifier is available.
    """
    if isinstance(item, Pattern):
        return item.pattern_id or item.name or f"pattern_{fallback_index}"
    if isinstance(item, Waypoint):
        return item.name or f"waypoint_{fallback_index}"
    return item.site_name or f"line_{fallback_index}"


def build_graph(
    aircraft: Aircraft,
    flight_lines: list[FlightLine | Pattern | Waypoint],
    airports: list[Airport],
    start_offset: float = 5,
    end_offset: float = 1,
    wind_speed: Quantity | None = None,
    wind_direction: float | None = None,
    wind_source: WindField | None = None,
    takeoff_time: datetime.datetime | None = None,
) -> nx.DiGraph:
    """
    Build a directed graph connecting airports and visit-item endpoints.

    Each input item is one of:

    - :class:`~hyplan.flight_line.FlightLine` — a single bidirectional
      flight line.
    - :class:`~hyplan.pattern.Pattern` — an atomic, direction-locked
      composite visit item.
    - :class:`~hyplan.waypoint.Waypoint` — a single point in space, with
      optional ``delay`` for in-place loiter time.

    Patterns and bare Waypoints are represented as a single pair of
    endpoint nodes (entry/exit) with one forward along-edge — there is no
    individual graph node for an internal pattern leg, and a Waypoint's
    two endpoint nodes share the same waypoint reference. This is what
    enforces atomicity in ``greedy_optimize``.

    Nodes:
        - Airport nodes keyed by ICAO code
        - Visit-item endpoint nodes keyed by ``"{key}_start"`` and ``"{key}_end"``,
          where ``key`` is derived from the item's ``site_name`` (FlightLine),
          ``pattern_id``/``name`` (Pattern), or ``name`` (Waypoint).

    Edges:
        - flight_line: along each FlightLine (both directions)
        - pattern: along each Pattern (forward only — entry -> exit)
        - waypoint: along each bare Waypoint (forward only; weight equals
          ``waypoint.delay`` in hours, or 0)
        - departure: airport -> visit-item endpoint
        - transit: between visit-item endpoints (via Dubins path)
        - return: visit-item endpoint -> airport

    All edge weights are transit time in hours, including wind and each
    line's run-in and run-out.  Edges into and out of a FlightLine's ``_end``
    and ``_start`` nodes use the heading flown in that direction.

    Args:
        aircraft: Aircraft to use for performance calculations.
        flight_lines: List of ``FlightLine | Pattern | Waypoint`` objects
            to schedule. (Parameter name retained for backward
            compatibility; the optimizer now also accepts ``Pattern`` and
            bare ``Waypoint`` objects in this list.)
        airports: List of Airport objects (potential departure/return/refuel points).
        start_offset: Run-in before each flight line (nautical miles).  This
            and the remaining arguments mean the same, and have the same
            defaults, as in :func:`~hyplan.planning.compute_flight_plan`.
        end_offset: Run-out after each flight line (nautical miles).
        wind_speed: Constant wind speed.
        wind_direction: Direction the wind blows from (degrees true).
        wind_source: Wind field, used instead of a constant wind.
        takeoff_time: UTC time at which a gridded ``wind_source`` is sampled,
            for all edges.

    Returns:
        nx.DiGraph with time-weighted edges.
    """
    _validate_wind_args(wind_speed, wind_direction, wind_source, takeoff_time)
    costs = _CostModel(
        aircraft, start_offset, end_offset,
        wind_speed, wind_direction, wind_source, takeoff_time,
    )
    G = nx.DiGraph()

    # Assign unique keys to visit items (FlightLine | Pattern). Stored as
    # a list[(item, key)] rather than dict[item, key] because Pattern is
    # a default-mutable @dataclass and therefore unhashable; FlightLine is
    # hashable by identity but we use a list uniformly for both kinds.
    item_keys: list[tuple[FlightLine | Pattern | Waypoint, str]] = []
    seen_keys: set[str] = set()
    collision_counter: dict[str, int] = {}
    for item in flight_lines:
        base = _item_base_key(item, fallback_index=len(item_keys))
        key = base
        while key in seen_keys:
            collision_counter[base] = collision_counter.get(base, 0) + 1
            key = f"{base}_{collision_counter[base]}"
        seen_keys.add(key)
        item_keys.append((item, key))

    leg_ends = {key: _item_leg_ends(costs, item) for item, key in item_keys}

    def _add_timed_edge(u: str, v: str, edgetype: str, time_fn: Callable[[], float], **attrs: Any) -> None:
        """Add an edge, or warn and leave it out if it can't be flown."""
        try:
            G.add_edge(u, v, weight=time_fn(), edgetype=edgetype, **attrs)
        except (HyPlanValueError, HyPlanRuntimeError, ValueError) as e:
            logger.warning(f"Could not compute {edgetype} {u} -> {v}: {e}")

    # --- Add airport nodes ---
    for airport in airports:
        G.add_node(airport.icao_code, nodetype="airport", obj=airport)

    # --- Add visit-item endpoint nodes and along-item edges ---
    for item, key in item_keys:
        start_node = f"{key}_start"
        end_node = f"{key}_end"
        if isinstance(item, Pattern):
            kind, attr = "pattern", "pattern"
            entry_wp, exit_wp = item.entry_waypoint, item.exit_waypoint
        elif isinstance(item, Waypoint):
            kind, attr = "waypoint", "waypoint_item"
            entry_wp = exit_wp = item
        else:
            kind, attr = "flight_line", "flight_line"
            entry_wp, exit_wp = item.waypoint1, item.waypoint2

        for node, wp, endpoint in ((start_node, entry_wp, "start"), (end_node, exit_wp, "end")):
            G.add_node(node, nodetype=f"{kind}_endpoint", waypoint=wp,
                       endpoint=endpoint, **{attr: item})
        _add_timed_edge(start_node, end_node, kind, partial(costs.internal, item),
                        direction="forward", **{attr: item})
        # Only FlightLines are reversible; Patterns and bare Waypoints are
        # direction-locked and get no reverse along-edge.
        if isinstance(item, FlightLine):
            _add_timed_edge(end_node, start_node, kind, partial(costs.internal, item.reverse()),
                            direction="reverse", **{attr: item})

    # --- Add departure and return edges between airports and visit items ---
    for airport in airports:
        for _item, key in item_keys:
            arrivals, departures = leg_ends[key]
            for endpoint in ("start", "end"):
                node = f"{key}_{endpoint}"
                _add_timed_edge(airport.icao_code, node, "departure",
                                partial(costs.departure, airport, arrivals[endpoint].wp))
                _add_timed_edge(node, airport.icao_code, "return",
                                partial(costs.arrival, departures[endpoint].wp, airport))

    # --- Add ferry edges between airports ---
    for a1, a2 in itertools.permutations(airports, 2):
        if a1.icao_code != a2.icao_code:
            _add_timed_edge(a1.icao_code, a2.icao_code, "transit", partial(costs.ferry, a1, a2))

    # --- Add transit edges between visit items ---
    for (_i1, key1), (_i2, key2) in itertools.permutations(item_keys, 2):
        for ep1, departure in leg_ends[key1][1].items():
            for ep2, arrival in leg_ends[key2][0].items():
                _add_timed_edge(f"{key1}_{ep1}", f"{key2}_{ep2}", "transit",
                                partial(costs.transit, departure, arrival))

    # Stash item_keys on the graph so greedy_optimize can reuse it without
    # rebuilding (and without risking inconsistency with build_graph's keying).
    G.graph["item_keys"] = item_keys
    return G


def _find_closest_unvisited_item(
    G: nx.DiGraph,
    current_node: str,
    visited_items: set[str],
    item_keys: list[tuple[FlightLine | Pattern | Waypoint, str]],
    airports: list[Airport] | None = None,
    time_since_refuel: float = 0.0,
    time_elapsed: float = 0.0,
    max_endurance: float = float("inf"),
    max_daily_flight_time: float = float("inf"),
    takeoff_landing_overhead: float = 0.0,
    refuel_time: float = 0.0,
    return_to: str | None = None,
) -> tuple[str | None, str | None, float | None]:
    """
    Find the closest unvisited visit item (FlightLine, Pattern, or bare
    Waypoint) that is feasible within constraints.

    A visit item is feasible if the aircraft can transit to it, traverse it,
    and reach the closest airport within endurance, and can still end the day
    at ``return_to`` (refueling on the way if it has to) within the daily
    limit. If ``return_to`` can't be reached at all, or isn't given, the
    daily limit is checked against the closest airport instead. For FlightLines, both endpoints are considered as candidate
    entries; for Patterns and bare Waypoints, only the entry node
    (``_start``) is a candidate because they are direction-locked. The
    graph topology — Patterns and Waypoints have a forward along-edge but
    no reverse along-edge — automatically excludes reverse traversal via
    the ``has_edge`` guard below.

    Candidates are ranked by transit-to-entry time only; traversal and
    return times enter the feasibility checks but not the ranking.

    Returns:
        (item_key, entry_node, time_to_entry) or (None, None, None) if none feasible.
    """
    best_key = None
    best_node = None
    best_time = float("inf")

    for _item, key in item_keys:
        if key in visited_items:
            continue
        for endpoint in ["start", "end"]:
            node = f"{key}_{endpoint}"
            exit_node = _opposite_endpoint(node)
            if not G.has_edge(current_node, node):
                continue
            # For Patterns, only the forward along-edge exists, so entering
            # from `_end` would have no along-edge to traverse — skip those.
            if not G.has_edge(node, exit_node):
                continue

            t_entry = G[current_node][node]["weight"]
            t_line = G[node][exit_node]["weight"]

            # Find time to closest airport from exit
            t_return = float("inf")
            if airports is not None:
                for airport in airports:
                    icao = airport.icao_code
                    if G.has_edge(exit_node, icao):
                        t_return = min(t_return, G[exit_node][icao]["weight"])

            total_leg = t_entry + t_line + t_return + takeoff_landing_overhead

            # Check endurance constraint
            if time_since_refuel + total_leg > max_endurance:
                continue
            # Only candidates that would win need the daily time check.
            if t_entry >= best_time:
                continue
            t_home = None
            if return_to is not None and airports is not None:
                t_home = _time_to_end_day(
                    G, exit_node, airports, return_to,
                    time_since_refuel + t_entry + t_line,
                    max_endurance, refuel_time, takeoff_landing_overhead,
                )
            if t_home is None:
                t_home = t_return + takeoff_landing_overhead
            if time_elapsed + t_entry + t_line + t_home <= max_daily_flight_time:
                best_time = t_entry
                best_key = key
                best_node = node

    if best_key is None:
        return None, None, None
    return best_key, best_node, best_time


def _time_to_end_day(
    G: nx.DiGraph,
    node: str,
    airports: list[Airport],
    return_to: str,
    time_since_refuel: float,
    max_endurance: float,
    refuel_time: float,
    takeoff_landing_overhead: float,
) -> float | None:
    """Hours from *node* until the aircraft has landed at ``return_to``.

    Includes overhead and, when the direct leg exceeds remaining endurance,
    the refuel stop :func:`greedy_optimize` would insert. ``None`` if there is
    no feasible way there.
    """
    if not G.has_edge(node, return_to):
        return None
    direct = G[node][return_to]["weight"] + takeoff_landing_overhead
    if time_since_refuel + direct <= max_endurance:
        return float(direct)
    stop, t_stop = _find_best_refuel_airport(
        G, node, airports, set(), [], time_since_refuel, 0.0,
        max_endurance, float("inf"), refuel_time, takeoff_landing_overhead,
        return_to=return_to,
    )
    if stop is None:
        return None
    return float(
        t_stop + takeoff_landing_overhead + refuel_time
        + G[stop][return_to]["weight"] + takeoff_landing_overhead
    )


def _find_closest_airport(G: nx.DiGraph, current_node: str, airports: list[Airport]) -> tuple[str | None, float]:
    """
    Find the closest airport from the current node.

    Returns:
        (airport_icao, time_to_airport) or (None, inf) if unreachable.
    """
    best_icao = None
    best_time = float("inf")

    for airport in airports:
        icao = airport.icao_code
        if G.has_edge(current_node, icao):
            t = G[current_node][icao]["weight"]
            if t < best_time:
                best_time = t
                best_icao = icao

    return best_icao, best_time


def _find_best_refuel_airport(
    G: nx.DiGraph,
    current_node: str,
    airports: list[Airport],
    visited_items: set[str],
    item_keys: list[tuple[FlightLine | Pattern | Waypoint, str]],
    time_since_refuel: float,
    time_elapsed: float,
    max_endurance: float,
    max_daily_flight_time: float,
    refuel_time: float,
    takeoff_landing_overhead: float,
    return_to: str | None = None,
    day_end_airport: str | None = None,
) -> tuple[str | None, float]:
    """
    Find the best airport to refuel at, ensuring that refueling there
    actually enables reaching at least one more unvisited visit item
    (FlightLine or Pattern) within both endurance and daily time limits,
    with the day ending at ``day_end_airport``.

    When ``return_to`` is given (end-of-day routing), the usefulness
    criterion is instead that the ``return_to`` airport is reachable on a
    fresh tank after refueling. The daily budget is deliberately not
    enforced for that terminal leg — the aircraft has to land somewhere —
    so the caller is responsible for flagging any daily-time overrun.

    Returns:
        (airport_icao, time_to_airport) or (None, inf) if no useful refuel exists.
    """
    best_icao = None
    best_time = float("inf")

    for airport in airports:
        icao = airport.icao_code
        if not G.has_edge(current_node, icao):
            continue
        t_to_airport = G[current_node][icao]["weight"]

        # Check we can reach this airport within current endurance
        if time_since_refuel + t_to_airport + takeoff_landing_overhead > max_endurance:
            continue

        if return_to is not None:
            # Day-end routing: refueling here must put the return airport
            # within a fresh tank (transit + landing overhead).
            if not G.has_edge(icao, return_to):
                continue
            t_home = G[icao][return_to]["weight"]
            if t_home + takeoff_landing_overhead > max_endurance:
                continue
            if t_to_airport < best_time:
                best_time = t_to_airport
                best_icao = icao
            continue

        # Check that after refueling here, at least one unvisited item is
        # feasible under both endurance and daily flight time constraints.
        candidate_key, _, _ = _find_closest_unvisited_item(
            G, icao, visited_items, item_keys,
            airports=airports,
            time_since_refuel=0.0,
            time_elapsed=time_elapsed + t_to_airport + takeoff_landing_overhead + refuel_time,
            max_endurance=max_endurance,
            max_daily_flight_time=max_daily_flight_time,
            takeoff_landing_overhead=takeoff_landing_overhead,
            refuel_time=refuel_time,
            return_to=day_end_airport,
        )

        if candidate_key is not None and t_to_airport < best_time:
            best_time = t_to_airport
            best_icao = icao

    return best_icao, best_time


def _opposite_endpoint(node: str) -> str:
    """Given 'key_start', return 'key_end' and vice versa.

    Args:
        node: Graph node name ending in '_start' or '_end'.

    Returns:
        The complementary endpoint node name.

    Raises:
        ValueError: If node does not end with '_start' or '_end'.
    """
    if node.endswith("_start"):
        return node[:-6] + "_end"
    if node.endswith("_end"):
        return node[:-4] + "_start"
    raise HyPlanValueError(f"Node {node} is not a flight line endpoint")


@dataclass
class _Mission:
    """Everything a scheduling method needs, and how to report its schedule."""

    aircraft: Aircraft
    costs: _CostModel
    G: nx.DiGraph
    airports: list[Airport]
    takeoff_airport: Airport
    return_airport: Airport
    limits: Limits

    @property
    def takeoff(self) -> str:
        return self.takeoff_airport.icao_code

    @property
    def home(self) -> str:
        return self.return_airport.icao_code

    @classmethod
    def prepare(
        cls,
        aircraft: Aircraft,
        flight_lines: list[FlightLine | Pattern | Waypoint],
        airports: list[Airport],
        takeoff_airport: Airport,
        return_airport: Airport | None,
        max_endurance: float | None,
        refuel_time: float,
        max_daily_flight_time: float | None,
        takeoff_landing_overhead: float,
        max_days: int | None,
        costs: _CostModel,
    ) -> _Mission:
        """Fill in defaults and build the flight graph."""
        if return_airport is None:
            return_airport = takeoff_airport

        if max_endurance is None:
            if aircraft.endurance is None:
                raise HyPlanValueError(
                    "max_endurance must be specified when aircraft.endurance is None."
                )
            max_endurance = float(aircraft.endurance.m_as(ureg.hour))

        if max_daily_flight_time is None:
            max_daily_flight_time = max(_DEFAULT_DAILY_HOURS, max_endurance)

        # Both ends of the mission must be in the graph.
        by_code = {a.icao_code: a for a in airports}
        for airport in (takeoff_airport, return_airport):
            by_code.setdefault(airport.icao_code, airport)
        airports = list(by_code.values())

        logger.info(f"Building flight graph for {len(flight_lines)} items and {len(airports)} airports...")
        G = build_graph(aircraft, flight_lines, airports, **costs.planner_kwargs())
        return cls(
            aircraft, costs, G, airports, takeoff_airport, return_airport,
            Limits(max_endurance, max_daily_flight_time, refuel_time,
                   takeoff_landing_overhead, max_days),
        )

    def _limit_issues(self, schedule: Schedule) -> list[str]:
        """Describe flights and days that exceed their limits."""
        issues = []
        limits = self.limits
        for number, day in enumerate(schedule, 1):
            for sortie in day:
                hours = sortie_hours(self.G, sortie, limits)
                if hours > limits.max_endurance + 1e-6:
                    issues.append(
                        f"Day {number}: return leg {sortie[-2]} -> {sortie[-1]} "
                        f"needs {hours:.2f}h since the last refuel but max_endurance is "
                        f"{limits.max_endurance:.2f}h, and no feasible refuel stop "
                        f"exists; the schedule includes an infeasible return leg."
                    )
            hours = day_hours(self.G, day, limits)
            if hours > limits.max_daily + 1e-6:
                issues.append(
                    f"Day {number}: returning to {day[-1][-1]} brings the daily "
                    f"time to {hours:.2f}h, exceeding "
                    f"max_daily_flight_time ({limits.max_daily:.2f}h)."
                )
        return issues

    def result(self, schedule: Schedule, issues: list[str], method: str) -> dict[str, Any]:
        """Build the public result dict from a schedule."""
        G, limits = self.G, self.limits
        item_keys = G.graph["item_keys"]
        key_to_item = {key: item for item, key in item_keys}
        issues = list(issues)

        sorties: list[Sortie] = []
        flight_sequence: list[FlightLine | Pattern | Waypoint] = []
        refuel_stops: list[str] = []
        route = [self.takeoff]
        visited = set()
        for number, day in enumerate(schedule, 1):
            refuel_stops += [nodes[-1] for nodes in day[:-1]]
            for nodes in day:
                route += nodes if route[-1] != nodes[0] else nodes[1:]
                flown: list[FlightLine | Pattern | Waypoint] = []
                for entry, _exit in sortie_items(G, nodes):
                    key = item_key(entry)
                    visited.add(key)
                    item = key_to_item[key]
                    # Patterns and bare Waypoints are always flown forward.
                    if isinstance(item, FlightLine) and entry.endswith("_end"):
                        item = item.reverse()
                    flown.append(item)
                flight_sequence += flown

                start = G.nodes[nodes[0]]["obj"]
                landing = G.nodes[nodes[-1]].get("obj")
                is_ferry = not flown and landing is not None
                sorties.append(Sortie(
                    number=len(sorties) + 1,
                    day=number,
                    takeoff_airport=start,
                    return_airport=landing,
                    flight_sequence=(
                        [_ferry_waypoint(self.aircraft, start, landing)] if is_ferry else flown),
                    estimated_time=sortie_hours(G, nodes, limits),
                    is_ferry=is_ferry,
                ))

        for message in self._limit_issues(schedule):
            logger.warning(message)
            issues.append(message)

        # Items that were never flown, in input order.
        skipped = [key for _item, key in item_keys if key not in visited]
        if skipped:
            if limits.max_days is not None and len(schedule) >= limits.max_days:
                reason = f"the schedule reached max_days ({limits.max_days})"
            else:
                reason = (
                    f"none fits within max_endurance ({limits.max_endurance:.2f}h) and "
                    f"max_daily_flight_time ({limits.max_daily:.2f}h)"
                )
            message = (
                f"{len(skipped)} of {len(item_keys)} item(s) not scheduled "
                f"because {reason}: {', '.join(skipped)}."
            )
            logger.warning(message)
            issues.append(message)

        daily_times = [day_hours(G, day, limits) for day in schedule]
        logger.info(
            f"Optimization complete: {len(visited)}/{len(item_keys)} items covered "
            f"over {len(daily_times)} day(s)"
            + (f", {len(skipped)} skipped" if skipped else "")
            + f", total time: {sum(daily_times):.2f}h"
        )
        return {
            "sorties": sorties,
            "flight_sequence": flight_sequence,
            "route": route,
            "total_time": sum(daily_times),
            "daily_times": daily_times,
            "items_covered": len(visited),
            "items_skipped": skipped,
            # Line counts expand line-based Patterns into their legs, and leave
            # out waypoint-based Patterns and bare Waypoints.
            "lines_covered": sum(_item_line_count(item) for item in flight_sequence),
            "lines_skipped": [
                leg_key
                for key in skipped
                for leg_key in _item_skipped_line_keys(key_to_item[key], key)
            ],
            "refuel_stops": refuel_stops,
            "days_used": len(daily_times),
            "issues": issues,
            "method": method,
            "takeoff_airport": self.takeoff_airport,
            "return_airport": self.return_airport,
            "graph": G,
            "planning_options": self.costs.planner_kwargs(),
            "max_endurance": limits.max_endurance,
            "refuel_time": limits.refuel_time,
            "takeoff_landing_overhead": limits.overhead,
        }


def _greedy_schedule(mission: _Mission) -> tuple[Schedule, list[str]]:
    """Nearest-neighbor schedule, and any issues met while building it."""
    G, airports = mission.G, mission.airports
    item_keys = G.graph["item_keys"]
    max_endurance = mission.limits.max_endurance
    max_daily_flight_time = mission.limits.max_daily
    refuel_time = mission.limits.refuel_time
    takeoff_landing_overhead = mission.limits.overhead
    max_days = mission.limits.max_days

    visited_items: set[str] = set()

    schedule: Schedule = []
    issues: list[str] = []

    logger.info(f"Starting greedy optimization from {mission.takeoff}")

    day_start_node = mission.takeoff

    # Terminates without max_days: a day that completes nothing ends the loop.
    for day in itertools.count(1):
        if len(visited_items) >= len(item_keys):
            break
        if max_days is not None and day > max_days:
            break

        logger.info(f"--- Day {day} ---")
        items_at_day_start = len(visited_items)
        daily_time = 0.0
        time_since_refuel = 0.0
        current_node = day_start_node
        if current_node not in G:
            message = (
                f"Day {day}: start airport {current_node} has no node in the "
                f"flight graph; stopping optimization."
            )
            logger.warning(message)
            issues.append(message)
            break
        sorties: list[list[str]] = []
        sortie = [current_node]

        while len(visited_items) < len(item_keys):
            # Find closest feasible unvisited visit item (FlightLine or Pattern)
            next_key, entry_node, time_to_entry = _find_closest_unvisited_item(
                G, current_node, visited_items, item_keys,
                airports=airports,
                time_since_refuel=time_since_refuel,
                time_elapsed=daily_time,
                max_endurance=max_endurance,
                max_daily_flight_time=max_daily_flight_time,
                takeoff_landing_overhead=takeoff_landing_overhead,
                refuel_time=refuel_time,
                return_to=mission.home,
            )

            if next_key is not None:
                # Fly to the item and across it (along-line for FlightLine,
                # entry -> exit for Pattern). Atomicity for Patterns is
                # enforced by the graph topology: only the forward along-edge
                # exists for Pattern items, so the optimizer cannot enter
                # from `_end` or split the pattern apart.
                assert entry_node is not None
                assert time_to_entry is not None
                exit_node = _opposite_endpoint(entry_node)
                time_along_line = G[entry_node][exit_node]["weight"]

                daily_time += time_to_entry
                time_since_refuel += time_to_entry

                daily_time += time_along_line
                time_since_refuel += time_along_line
                sortie += [entry_node, exit_node]

                visited_items.add(next_key)
                current_node = exit_node

                logger.info(
                    f"  Flew {next_key} ({len(visited_items)}/{len(item_keys)}), "
                    f"day time: {daily_time:.2f}h, since refuel: {time_since_refuel:.2f}h"
                )
            else:
                # No feasible item from current position — try refueling
                is_at_airport = G.nodes[current_node].get("nodetype") == "airport"
                if is_at_airport:
                    refuel_icao: str | None = current_node
                    time_to_refuel_airport = 0.0
                    # Already on the ground — no landing overhead for an
                    # in-place refuel.
                    landing_overhead = 0.0
                    # Even at an airport, verify refueling is useful: after
                    # refueling here, at least one unvisited item must be
                    # feasible under both endurance and daily time limits.
                    candidate_key, _, _ = _find_closest_unvisited_item(
                        G, current_node, visited_items, item_keys,
                        airports=airports,
                        time_since_refuel=0.0,
                        time_elapsed=daily_time + refuel_time,
                        max_endurance=max_endurance,
                        max_daily_flight_time=max_daily_flight_time,
                        takeoff_landing_overhead=takeoff_landing_overhead,
                        refuel_time=refuel_time,
                        return_to=mission.home,
                    )
                    if candidate_key is None:
                        logger.info(f"Day {day}: No feasible items remain from {current_node}. Ending day.")
                        break
                else:
                    landing_overhead = takeoff_landing_overhead
                    refuel_icao, time_to_refuel_airport = _find_best_refuel_airport(
                        G, current_node, airports, visited_items, item_keys,
                        time_since_refuel, daily_time, max_endurance,
                        max_daily_flight_time, refuel_time, takeoff_landing_overhead,
                        day_end_airport=mission.home,
                    )

                if refuel_icao is None:
                    logger.info(f"Day {day}: No useful refueling option. Ending day.")
                    break

                # Check daily time allows transit to airport + landing + refuel
                if daily_time + time_to_refuel_airport + landing_overhead + refuel_time > max_daily_flight_time:
                    logger.info(f"Day {day}: Not enough daily time to refuel. Ending day.")
                    break

                logger.info(f"Refueling at {refuel_icao} (time since last refuel: {time_since_refuel:.2f}h)")
                daily_time += time_to_refuel_airport + landing_overhead
                if refuel_icao != current_node:
                    sorties.append([*sortie, refuel_icao])
                    sortie = [refuel_icao]
                time_since_refuel = 0.0
                current_node = refuel_icao
                daily_time += refuel_time

        if len(visited_items) == items_at_day_start:
            # A zero-progress day leaves the aircraft at its start airport
            # with a full daily budget already spent trying, so later days
            # would repeat the same outcome.
            logger.info(f"Day {day}: No items completed; stopping optimization.")
            break

        # Return to airport at end of day, refueling en route if the
        # direct leg exceeds remaining endurance.
        return_icao = mission.home
        if current_node != return_icao:
            if not G.has_edge(current_node, return_icao):
                message = (
                    f"Day {day}: no return edge from {current_node} to "
                    f"{return_icao} in the flight graph; the day ends "
                    f"without reaching the return airport."
                )
                logger.warning(message)
                issues.append(message)
                if len(sortie) > 1:
                    sorties.append(sortie)
            else:
                return_t = G[current_node][return_icao]["weight"]
                if time_since_refuel + return_t + takeoff_landing_overhead > max_endurance:
                    refuel_icao, time_to_refuel_airport = _find_best_refuel_airport(
                        G, current_node, airports, visited_items, item_keys,
                        time_since_refuel, daily_time, max_endurance,
                        max_daily_flight_time, refuel_time,
                        takeoff_landing_overhead,
                        return_to=return_icao,
                    )
                    if refuel_icao is not None:
                        logger.info(
                            f"Day {day}: refueling at {refuel_icao} en route to {return_icao}"
                        )
                        daily_time += time_to_refuel_airport + takeoff_landing_overhead + refuel_time
                        sorties.append([*sortie, refuel_icao])
                        sortie = [refuel_icao]
                        current_node = refuel_icao
                        return_t = G[current_node][return_icao]["weight"]
                daily_time += return_t + takeoff_landing_overhead
                sorties.append([*sortie, return_icao])
                current_node = return_icao

        schedule.append(sorties)
        if G.nodes[current_node]["nodetype"] != "airport":
            logger.info(f"Day {day}: The aircraft has not landed; stopping optimization.")
            break
        day_start_node = current_node
        logger.info(f"Day {day} complete: {daily_time:.2f}h flown")

    return schedule, issues


def greedy_optimize(
    aircraft: Aircraft,
    flight_lines: list[FlightLine | Pattern | Waypoint],
    airports: list[Airport],
    takeoff_airport: Airport,
    return_airport: Airport | None = None,
    max_endurance: float | None = None,
    refuel_time: float = 0.5,
    max_daily_flight_time: float | None = None,
    takeoff_landing_overhead: float = 0.25,
    max_days: int | None = None,
    start_offset: float = 5,
    end_offset: float = 1,
    wind_speed: Quantity | None = None,
    wind_direction: float | None = None,
    wind_source: WindField | None = None,
    takeoff_time: datetime.datetime | None = None,
    improve: bool = True,
) -> dict[str, Any]:
    """
    Greedy nearest-neighbor optimization of visit-item ordering, followed by
    local improvement of each flight.

    Builds a graph of all visit items and airports, then iteratively
    selects the closest feasible unvisited item, inserting refuel stops
    when endurance limits would be exceeded. Supports multi-day missions
    where daily flight time resets each day; day 1 departs from
    ``takeoff_airport`` and each subsequent day departs from wherever the
    previous day ended (normally ``return_airport``). See
    :func:`optimize_route` for a slower search that usually does better.

    Args:
        aircraft: Aircraft performing the mission.
        flight_lines: List of ``FlightLine | Pattern | Waypoint`` objects
            to cover. Patterns and bare Waypoints are treated as **atomic**
            visit items: the optimizer may reorder a Pattern or Waypoint
            relative to other items but never splits it apart. Pattern
            traversal is direction-locked (entry -> exit). A bare Waypoint
            has identical entry/exit (a single point); its internal time
            equals ``waypoint.delay`` (loiter), or 0 if unset, and a
            ``delay`` too large to fit in remaining endurance forces a
            refuel **before** the waypoint, never inside the loiter.
        airports: List of Airport objects available for refueling.
            ``takeoff_airport`` and ``return_airport`` are added if missing.
        takeoff_airport: Departure airport.
        return_airport: Return airport (defaults to takeoff_airport).
        max_endurance: Maximum flight time in hours before refueling.
            Defaults to aircraft.endurance.
        refuel_time: Time in hours for refueling stop (default 0.5).
        max_daily_flight_time: Maximum hours per day, counting flights,
            overhead and refueling stops. Defaults to 8 hours, or
            ``max_endurance`` if that is longer.
        takeoff_landing_overhead: Time in hours for takeoff/landing procedures
            not captured in route calculations (default 0.25). Every
            feasibility check reserves one overhead per airborne cycle
            (takeoff to landing), and the reported times charge it the
            same way: once at each landing (refuel stops and the
            end-of-day return).
        max_days: Maximum number of flight days. By default, as many as it
            takes to fly everything that fits within the other limits.
        start_offset: Run-in before each flight line (nautical miles).  This
            and the remaining arguments mean the same, and have the same
            defaults, as in :func:`~hyplan.planning.compute_flight_plan`.
        end_offset: Run-out after each flight line (nautical miles).
        wind_speed: Constant wind speed.
        wind_direction: Direction the wind blows from (degrees true).
        wind_source: Wind field, used instead of a constant wind.
        takeoff_time: UTC takeoff time.  A gridded ``wind_source`` is sampled
            at this time for the whole schedule, so estimates for later days
            are approximate; :func:`plan_sorties` uses each leg's own time.
        improve: Shorten each flight by reordering and reversing its items
            (2-opt and or-opt) once the schedule is built. Items stay in the
            flight they were assigned to, so no limit can be broken. Pass
            ``False`` for the plain nearest-neighbor order.

    Returns:
        dict with:
            - "sorties": list of :class:`Sortie`, one per takeoff-to-landing
              flight. **Plan from these** (see :func:`plan_sorties`), not
              from "flight_sequence", whenever there is more than one.
            - "flight_sequence": list of ``FlightLine | Pattern | Waypoint``
              objects in the order they were scheduled. FlightLines may be
              reversed from their original orientation; Patterns and bare
              Waypoints appear unchanged (direction-locked entry -> exit).
              Spans the whole mission without marking refuel stops or days.
            - "items_covered": ``int`` — number of completed visit items
              (each Pattern, FlightLine, or Waypoint counts as 1).
            - "items_skipped": ``list[str]`` — keys of visit items the
              optimizer was unable to schedule.
            - "lines_covered": ``int`` — number of actual flight-line legs
              completed. A line-based Pattern contributes one per internal
              leg; a waypoint-based Pattern or bare Waypoint contributes 0.
              For all-FlightLine input this equals ``items_covered``.
            - "lines_skipped": ``list[str]`` — keys of the actual
              flight-line legs that were skipped. A skipped line-based
              Pattern is expanded to ``"{item_key}:{line_id}"`` for each
              of its internal legs; skipped waypoint-based Patterns and
              bare Waypoints contribute nothing.
            - "route": list of node names traversed
            - "total_time": total mission time in hours (across all days),
              including takeoff/landing overhead and refuel stops
            - "daily_times": list of flight time per day
            - "refuel_stops": list of airport ICAO codes where refueling occurred
            - "days_used": number of days used
            - "issues": list of warning strings for any constraint the
              emitted schedule could not honor (e.g. an end-of-day return
              leg that exceeds remaining endurance with no feasible refuel
              stop, or a return edge missing from the graph), and for items
              that were not scheduled
            - "method": how the schedule was found (``"greedy"`` here)
            - "takeoff_airport": Airport object
            - "return_airport": Airport object
            - "graph": the constructed DiGraph
            - "planning_options": offsets, wind and takeoff time used, as
              ``compute_flight_plan`` keyword arguments
            - "max_endurance", "refuel_time", "takeoff_landing_overhead": the
              values used, in hours
    """
    mission = _Mission.prepare(
        aircraft, flight_lines, airports, takeoff_airport, return_airport,
        max_endurance, refuel_time, max_daily_flight_time,
        takeoff_landing_overhead, max_days,
        _CostModel(
            aircraft, start_offset, end_offset,
            wind_speed, wind_direction, wind_source, takeoff_time,
        ),
    )
    schedule, issues = _greedy_schedule(mission)
    if improve:
        schedule = reorder_sorties(mission.G, schedule)
    return mission.result(schedule, issues, "greedy")


def optimize_route(
    aircraft: Aircraft,
    flight_lines: list[FlightLine | Pattern | Waypoint],
    airports: list[Airport],
    takeoff_airport: Airport,
    return_airport: Airport | None = None,
    *,
    time_limit: float = 5.0,
    minimize: Literal["time", "days"] = "time",
    max_endurance: float | None = None,
    refuel_time: float = 0.5,
    max_daily_flight_time: float | None = None,
    takeoff_landing_overhead: float = 0.25,
    max_days: int | None = None,
    start_offset: float = 5,
    end_offset: float = 1,
    wind_speed: Quantity | None = None,
    wind_direction: float | None = None,
    wind_source: WindField | None = None,
    takeoff_time: datetime.datetime | None = None,
) -> dict[str, Any]:
    """
    Optimize the whole schedule with the OR-Tools routing solver.

    Slower than :func:`greedy_optimize`, but usually finds shorter missions,
    most of all for large or scattered surveys, because it can move items
    between flights and days.  Requires ``pip install hyplan[routing]``.

    Starts from the :func:`greedy_optimize` schedule and looks for one that
    flies more items or, failing that, takes less total time (or fewer days;
    see ``minimize``).  It covers all days together, and may add one day if
    the greedy schedule skipped items and ``max_days`` allows it.  Every day
    ends at ``return_airport``.  The solver's answer is checked against every limit
    independently, and the greedy schedule is returned if it isn't better.
    If the greedy schedule breaks a limit, any legal schedule is preferred,
    even one that flies fewer items.

    The search stops at a time limit, so results can differ between runs and
    computers.  There is no guarantee that the schedule is the best possible.

    Args:
        time_limit: Maximum solver time in seconds (default 5).  It stops
            sooner if it goes a while without improving.  Building the flight
            graph takes extra time, which grows with the square of the number
            of items and is longer with wind.
        minimize: ``"time"`` (default) for the least total time, including
            refueling stops, or ``"days"`` for the fewest days, then the least
            time.  Flying more items always comes first.

    All other arguments are the same as for :func:`greedy_optimize`.

    Returns:
        The same dict as :func:`greedy_optimize`.  ``"method"`` is
        ``"ortools"``, or ``"greedy"`` if the solver found nothing better.

    Raises:
        HyPlanRuntimeError: If OR-Tools is not installed.
    """
    if time_limit <= 0:
        raise HyPlanValueError("time_limit must be positive.")
    if minimize not in ("time", "days"):
        raise HyPlanValueError(f'minimize must be "time" or "days", not {minimize!r}.')
    _require_ortools()
    mission = _Mission.prepare(
        aircraft, flight_lines, airports, takeoff_airport, return_airport,
        max_endurance, refuel_time, max_daily_flight_time,
        takeoff_landing_overhead, max_days,
        _CostModel(
            aircraft, start_offset, end_offset,
            wind_speed, wind_direction, wind_source, takeoff_time,
        ),
    )
    G, limits = mission.G, mission.limits
    greedy, issues = _greedy_schedule(mission)
    greedy = reorder_sorties(G, greedy)

    def score(schedule: Schedule) -> tuple[int, int, float]:
        items = sum(len(sortie_items(G, s)) for day in schedule for s in day)
        days_used = len(schedule) if minimize == "days" else 0
        return -items, days_used, schedule_hours(G, schedule, limits)

    n_flown = -score(greedy)[0]
    if n_flown == 0:
        return mission.result(greedy, issues, "greedy")
    # A greedy schedule that breaks a limit can't be improved on, only replaced.
    legal = not find_violations(G, greedy, limits, mission.takeoff, mission.home)
    start: Schedule = greedy if legal else []

    days = len(greedy)
    if n_flown < len(G.graph["item_keys"]) and (limits.max_days is None or days < limits.max_days):
        days += 1  # room to fit in what greedy skipped
    best, method = start, "greedy"

    def search(initial: Schedule, days: int, seconds: float) -> bool:
        """Run the solver; keep its schedule if it is legal and better."""
        nonlocal best, method
        solved = solve_schedule(
            G, initial, limits, mission.takeoff, mission.home,
            [a.icao_code for a in mission.airports], days, seconds,
        )
        if solved is None:
            return False
        solved = reorder_sorties(G, solved)
        problems = find_violations(G, solved, limits, mission.takeoff, mission.home)
        if problems:
            logger.warning(f"Discarding the routing solver's schedule: {'; '.join(problems)}.")
            return False
        if score(solved) >= score(best):
            return False
        best, method = solved, "ortools"
        return True

    if minimize == "time":
        search(start, days, time_limit)
    else:
        # Find a short schedule, then repeatedly take away its lightest day
        # and search for a way to fit that day's items into the others.
        deadline = time.monotonic() + time_limit
        search(start, days, 0.4 * time_limit)
        while len(best) > 1:
            fewer = len(best) - 1
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            # The first day may start elsewhere, so it can't be the one removed.
            lightest = min(range(1, len(best)), key=lambda d: day_hours(G, best[d], limits))
            initial = [day for d, day in enumerate(best) if d != lightest]
            if not search(initial, fewer, remaining if fewer == 1 else 0.6 * remaining):
                break
    if method == "greedy":
        return mission.result(greedy, issues, method)
    return mission.result(best, [], method)


def plan_sorties(
    aircraft: Aircraft,
    result: dict[str, Any],
    **plan_kwargs: Any,
) -> list[gpd.GeoDataFrame]:
    """Compute a flight plan for every sortie in an optimized schedule.

    Each plan runs from one takeoff to the next landing, so refuel stops and
    overnight stops become separate flights that can be checked, plotted and
    exported on their own::

        result = greedy_optimize(aircraft, lines, airports, home, max_days=3)
        for sortie, plan in zip(result["sorties"], plan_sorties(aircraft, result)):
            to_kml(plan, f"day{sortie.day}_sortie{sortie.number}.kml")

    Each plan is checked with :func:`~hyplan.planning.validate_flight_plan`,
    using the optimizer's ``max_endurance``, and problems are logged as
    warnings.  Pass ``validate=False`` to skip that.

    Args:
        aircraft: The aircraft passed to the optimizer.
        result: Return value of :func:`greedy_optimize` or
            :func:`optimize_route`.
        **plan_kwargs: Extra or replacement arguments for
            :func:`~hyplan.planning.compute_flight_plan`.  Line offsets, wind
            and ``takeoff_time`` default to those the optimizer used; passing
            any wind argument replaces the optimizer's wind entirely.  With a
            ``takeoff_time``, each later day takes off 24 h after the previous
            one, and a flight after a refuel stop leaves once the flight
            before it has landed and refueled.

    Returns:
        One GeoDataFrame per sortie, in the order of ``result["sorties"]``,
        with ``day`` and ``sortie`` columns added.
    """
    options = dict(result["planning_options"])
    wind_args = ("wind_speed", "wind_direction", "wind_source")
    if any(plan_kwargs.get(name) is not None for name in wind_args):
        # A new wind replaces the optimizer's, whichever way each was given.
        options.update(dict.fromkeys(wind_args))
    options.update(plan_kwargs)
    first_takeoff = options.pop("takeoff_time")
    validate = options.pop("validate", True)
    turnaround_h = result["takeoff_landing_overhead"] + result["refuel_time"]

    plans = []
    takeoff = first_takeoff
    previous_day = None
    for sortie in result["sorties"]:
        if first_takeoff is not None and sortie.day != previous_day:
            takeoff = first_takeoff + datetime.timedelta(days=sortie.day - 1)
        previous_day = sortie.day
        plan = compute_flight_plan(
            aircraft,
            sortie.flight_sequence,
            takeoff_airport=sortie.takeoff_airport,
            return_airport=sortie.return_airport,
            takeoff_time=takeoff,
            validate=False,
            **options,
        )
        if validate:
            log_plan_issues(
                plan, aircraft, max_endurance=result["max_endurance"],
                label=f"Day {sortie.day}, sortie {sortie.number}",
            )
        plan["day"] = sortie.day
        plan["sortie"] = sortie.number
        plans.append(plan)
        if takeoff is not None:
            takeoff += datetime.timedelta(
                minutes=float(plan["time_to_segment"].sum()), hours=turnaround_h)
    return plans
