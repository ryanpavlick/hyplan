"""Schedule improvement on the optimizer's flight graph.

Works purely on node names and edge weights from
:func:`hyplan.flight_optimizer.build_graph`; see :mod:`hyplan.flight_optimizer`
for the public API.

A *schedule* is a list of days, a day is a list of sorties, and a sortie is the
list of graph nodes visited: an airport, ``entry, exit`` node pairs for each
item, and the landing airport (missing if no return leg could be computed).
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from dataclasses import dataclass
from typing import Any

import networkx as nx

from .exceptions import HyPlanRuntimeError

logger = logging.getLogger(__name__)

Sequence = list[tuple[str, str]]  # (entry node, exit node) per item
Schedule = list[list[list[str]]]

_TOLERANCE_H = 1e-6
_PATIENCE = 0.7  # stop after this fraction of the time limit without improvement
_MISSING_H = 1e6  # stands in for a leg that can't be flown
_NO_LIMIT_H = 1e4  # stands in for an infinite limit in the solver


@dataclass(frozen=True)
class Limits:
    """Operational limits, in hours."""

    max_endurance: float
    max_daily: float
    refuel_time: float
    overhead: float
    max_days: int | None = None


def _is_airport(G: nx.DiGraph, node: str) -> bool:
    return bool(G.nodes[node]["nodetype"] == "airport")


def item_key(node: str) -> str:
    """Item key of a ``{key}_start`` or ``{key}_end`` node."""
    return node.rsplit("_", 1)[0]


def sortie_items(G: nx.DiGraph, sortie: list[str]) -> Sequence:
    """The ``(entry, exit)`` node pairs flown in a sortie."""
    nodes = sortie[1:-1] if _is_airport(G, sortie[-1]) else sortie[1:]
    return list(zip(nodes[::2], nodes[1::2], strict=True))


def sortie_hours(G: nx.DiGraph, sortie: list[str], limits: Limits) -> float:
    """Takeoff-to-landing time, including overhead if it lands."""
    hours = sum(G[u][v]["weight"] for u, v in itertools.pairwise(sortie))
    return float(hours) + (limits.overhead if _is_airport(G, sortie[-1]) else 0.0)


def day_hours(G: nx.DiGraph, day: list[list[str]], limits: Limits) -> float:
    """Total time for a day, including refueling between its sorties."""
    return sum(sortie_hours(G, s, limits) for s in day) + limits.refuel_time * (len(day) - 1)


def schedule_hours(G: nx.DiGraph, schedule: Schedule, limits: Limits) -> float:
    """Total time for a schedule."""
    return sum(day_hours(G, day, limits) for day in schedule)


def find_violations(
    G: nx.DiGraph, schedule: Schedule, limits: Limits, takeoff: str, home: str,
) -> list[str]:
    """Describe every rule a schedule breaks; empty if it can be flown."""
    problems = []
    flown: list[str] = []
    here = takeoff
    if limits.max_days is not None and len(schedule) > limits.max_days:
        problems.append(f"uses {len(schedule)} days, limit {limits.max_days}")
    for number, day in enumerate(schedule, 1):
        legs_ok = True
        for sortie in day:
            if sortie[0] != here:
                problems.append(f"day {number}: departs {sortie[0]} but the aircraft is at {here}")
            here = sortie[-1]
            if any(not G.has_edge(u, v) for u, v in itertools.pairwise(sortie)):
                problems.append(f"day {number}: contains a leg that can't be flown")
                legs_ok = False
                continue
            flown += [item_key(entry) for entry, _exit in sortie_items(G, sortie)]
            hours = sortie_hours(G, sortie, limits)
            if hours > limits.max_endurance + _TOLERANCE_H:
                problems.append(
                    f"day {number}: {hours:.2f} h flight, endurance {limits.max_endurance:.2f} h")
        if here != home:
            problems.append(f"day {number}: ends at {here}, not {home}")
        if legs_ok and day_hours(G, day, limits) > limits.max_daily + _TOLERANCE_H:
            problems.append(f"day {number}: exceeds the daily limit")
    if len(flown) != len(set(flown)):
        problems.append("flies an item more than once")
    return problems


# ---------------------------------------------------------------------------
# 2-opt / or-opt within a sortie
# ---------------------------------------------------------------------------

def reorder_sorties(G: nx.DiGraph, schedule: Schedule) -> Schedule:
    """Shorten each sortie by reordering and reversing its items.

    Items never move between sorties and each sortie only gets shorter, so a
    schedule that met its limits still does.
    """
    return [[_reorder_sortie(G, sortie) for sortie in day] for day in schedule]


def _reorder_sortie(G: nx.DiGraph, sortie: list[str]) -> list[str]:
    items = sortie_items(G, sortie)
    start, end = sortie[0], sortie[-1]
    if not items or not _is_airport(G, end):
        # Without a landing, the next day continues from the last item.
        return sortie
    while True:
        better = _best_move(G, start, items, end)
        if better is None:
            break
        items = better
    return [start, *(node for item in items for node in item), end]


def _best_move(G: nx.DiGraph, start: str, items: Sequence, end: str) -> Sequence | None:
    """Best single 2-opt or or-opt move, or ``None`` if none shortens the sortie.

    Costs are direction-dependent (wind, turn headings, one-way items), so
    running totals are kept for flying the sequence both forward and reversed.
    Each move is then evaluated in constant time.
    """
    def w(u: str, v: str) -> float:
        data = G.get_edge_data(u, v)
        return float(data["weight"]) if data is not None else _MISSING_H

    n = len(items)
    # Flying item k in reverse enters at its exit node and leaves at its entry.
    before = [start, *(x for _e, x in items)]       # node left before item k
    after = [*(e for e, _x in items), end]          # node entered at position k
    fwd = [0.0]  # items 0..k flown forward, with the legs between them
    rev = [0.0]  # the same items flown in the opposite order and direction
    for k, (entry, exit_) in enumerate(items):
        fwd.append(fwd[-1] + w(entry, exit_) + (w(items[k - 1][1], entry) if k else 0.0))
        rev.append(rev[-1] + w(exit_, entry) + (w(entry, items[k - 1][1]) if k else 0.0))

    def run(totals: list[float], i: int, j: int) -> float:
        """Cost of items i..j inclusive, excluding the leg into item i."""
        total = totals[j + 1] - totals[i]
        if i:
            link = w(items[i - 1][1], items[i][0]) if totals is fwd else w(items[i][0], items[i - 1][1])
            total -= link
        return total

    best_gain = _TOLERANCE_H
    best: Sequence | None = None
    for i in range(n):
        for j in range(i, n):
            flown = w(before[i], items[i][0]) + run(fwd, i, j) + w(items[j][1], after[j + 1])
            backward = run(rev, i, j)
            # 2-opt: reverse items i..j in place.
            gain = flown - (w(before[i], items[j][1]) + backward + w(items[i][0], after[j + 1]))
            if gain > best_gain:
                best_gain = gain
                best = [*items[:i], *((x, e) for e, x in reversed(items[i:j + 1])), *items[j + 1:]]
            # Or-opt: move a run of up to three items elsewhere, either way round.
            if j - i > 2:
                continue
            closed = flown - w(before[i], after[j + 1])
            for p in (*range(i), *range(j + 2, n + 1)):  # insert before position p
                u, v = before[p], after[p]
                gap = w(u, v)
                for entry, exit_, inner, flip in (
                    (items[i][0], items[j][1], run(fwd, i, j), False),
                    (items[j][1], items[i][0], backward, True),
                ):
                    gain = closed - (w(u, entry) + inner + w(exit_, v) - gap)
                    if gain > best_gain:
                        best_gain = gain
                        moved = items[i:j + 1]
                        if flip:
                            moved = [(x, e) for e, x in reversed(moved)]
                        best = (
                            [*items[:p], *moved, *items[p:i], *items[j + 1:]] if p < i
                            else [*items[:i], *items[j + 1:p], *moved, *items[p:]]
                        )
    return best


# ---------------------------------------------------------------------------
# OR-Tools whole-schedule search
# ---------------------------------------------------------------------------

def _require_ortools() -> tuple[Any, Any]:
    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except ImportError:
        raise HyPlanRuntimeError(
            "OR-Tools is required for optimize_route. "
            "Install it with: pip install hyplan[routing]"
        ) from None
    return pywrapcp, routing_enums_pb2


def solve_schedule(
    G: nx.DiGraph,
    initial: Schedule,
    limits: Limits,
    takeoff: str,
    home: str,
    airports: list[str],
    days: int,
    time_limit: float,
) -> Schedule | None:
    """Search for a schedule of up to ``days`` days that flies the most items
    in the least time, starting from ``initial``.

    One routing "vehicle" is one day.  Each item is a pair of alternative
    stops (one per direction) of which at most one is visited, and refueling
    stops are optional copies of each airport.  The result is not guaranteed
    to satisfy the limits: check it with :func:`find_violations`.
    """
    pywrapcp, enums = _require_ortools()
    started = time.monotonic()

    # Integer milliseconds, rounded up so rounding can't hide an overrun.
    def ms(hours: float) -> int:
        return math.ceil(hours * 3.6e6)

    endurance = int(min(limits.max_endurance, _NO_LIMIT_H) * 3.6e6)
    daily = int(min(limits.max_daily, _NO_LIMIT_H) * 3.6e6)
    forbidden = 10 * (endurance + daily)
    skip_penalty = forbidden + (days + 1) * daily  # outweighs any time saved

    # --- Stops: (kind, node entered, node left) ---
    stops = [("depart", takeoff, takeoff)] + [("depart", home, home)] * (days - 1)
    stops += [("home", home, home)] * days
    items = []
    for _item, key in G.graph["item_keys"]:
        options = []
        for entry, exit_ in ((f"{key}_start", f"{key}_end"), (f"{key}_end", f"{key}_start")):
            if G.has_edge(entry, exit_):
                options.append(len(stops))
                stops.append(("item", entry, exit_))
        if options:
            items.append(options)
    used = [s[-1] for day in initial for s in day[:-1]]
    fuel_stops: dict[str, list[int]] = {}
    for airport in airports:
        copies = max(2 * days, used.count(airport) + 1)
        fuel_stops[airport] = list(range(len(stops), len(stops) + copies))
        stops += [("fuel", airport, airport)] * copies

    # --- Leg times, including the item flown or the landing at the far end ---
    def leg(a: tuple[str, str, str], b: tuple[str, str, str]) -> int:
        if a[0] == "depart" and b[0] == "home":
            return 0  # unused day
        data = G.get_edge_data(a[2], b[1])
        if data is None or a[0] == "home" or b[0] == "depart":
            return forbidden
        then = G[b[1]][b[2]]["weight"] if b[0] == "item" else limits.overhead
        return ms(data["weight"] + then)

    legs = [[leg(a, b) for b in stops] for a in stops]
    refuel = ms(limits.refuel_time)

    manager = pywrapcp.RoutingIndexManager(
        len(stops), days, list(range(days)), list(range(days, 2 * days)))
    routing = pywrapcp.RoutingModel(manager)
    to_index = manager.NodeToIndex

    elapsed = [[t + (refuel if a[0] == "fuel" else 0) for t in row]
               for a, row in zip(stops, legs, strict=True)]
    burned = [[-t for t in row] for row in legs]
    elapsed_cb = routing.RegisterTransitMatrix(elapsed)
    burned_cb = routing.RegisterTransitMatrix(burned)
    routing.SetArcCostEvaluatorOfAllVehicles(elapsed_cb)

    # Time of day, and endurance left (topped up only at fuel stops).
    routing.AddDimension(elapsed_cb, 0, daily, True, "time")
    routing.AddDimension(burned_cb, endurance, endurance, False, "endurance")
    left = routing.GetDimensionOrDie("endurance")
    solver = routing.solver()
    for day in range(days):
        left.CumulVar(routing.Start(day)).SetValue(endurance)
        left.SlackVar(routing.Start(day)).SetValue(0)
    for options in items:
        for stop in options:
            left.SlackVar(to_index(stop)).SetValue(0)
        routing.AddDisjunction([to_index(s) for s in options], skip_penalty, 1)
    for copies_of in fuel_stops.values():
        for stop in copies_of:
            index = to_index(stop)
            # A refuel fills the tank but can't overfill it.
            solver.Add(left.CumulVar(index) + left.SlackVar(index) <= endurance)
            routing.AddDisjunction([index], 0)
    if takeoff != home:
        # Only the first day leaves from the takeoff airport, so it must be flown.
        for day in range(1, days):
            solver.Add(routing.ActiveVehicleVar(0) >= routing.ActiveVehicleVar(day))

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = enums.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    params.local_search_metaheuristic = enums.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(max(1, int(time_limit * 1000)))

    # Stop early once a good part of the time limit brings no improvement.
    patience = time_limit * _PATIENCE
    progress = {"best": math.inf, "at": started}

    def on_solution() -> None:
        cost = routing.CostVar().Min()
        if cost < progress["best"]:
            progress["best"], progress["at"] = cost, time.monotonic()

    routing.AddAtSolutionCallback(on_solution)
    routing.AddSearchMonitor(solver.CustomLimit(
        lambda: math.isfinite(progress["best"]) and time.monotonic() - progress["at"] > patience))
    routing.CloseModelWithParameters(params)

    # --- Start from the initial schedule if the model accepts it ---
    stop_of = {s[1]: i for i, s in enumerate(stops) if s[0] == "item"}
    spare = {airport: list(copies_of) for airport, copies_of in fuel_stops.items()}
    routes = []
    for initial_day in initial:
        route = []
        for n, sortie in enumerate(initial_day):
            route += [to_index(stop_of[entry]) for entry, _exit in sortie_items(G, sortie)]
            if n < len(initial_day) - 1:
                route.append(to_index(spare[sortie[-1]].pop()))
        routes.append(route)
    routes += [[] for _ in range(days - len(routes))]
    hint = routing.ReadAssignmentFromRoutes(routes, True)
    if hint is None:
        logger.info("Routing solver could not start from the greedy schedule; starting afresh.")
        solution = routing.SolveWithParameters(params)
    else:
        solution = routing.SolveFromAssignmentWithParameters(hint, params)
    logger.info(f"Routing solver ran for {time.monotonic() - started:.1f}s")
    if solution is None:
        return None

    schedule: Schedule = []
    for day in range(days):
        index = routing.Start(day)
        sortie = [stops[manager.IndexToNode(index)][1]]
        sorties = []
        while not routing.IsEnd(index):
            index = solution.Value(routing.NextVar(index))
            kind, entered, exited = stops[manager.IndexToNode(index)]
            if kind == "item":
                sortie += [entered, exited]
            else:
                sortie.append(entered)
                sorties.append(sortie)
                sortie = [entered]
        if any(len(s) > 2 for s in sorties):
            schedule.append(sorties)
    return schedule
