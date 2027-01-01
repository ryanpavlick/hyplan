"""Tests for 2-opt improvement and the OR-Tools route optimizer."""

import datetime
import itertools
import random

import networkx as nx
import pytest

from hyplan import KingAirB200, greedy_optimize, optimize_route, plan_sorties
from hyplan import flight_optimizer as fo
from hyplan._route_search import (
    Limits,
    _best_move,
    find_violations,
    reorder_sorties,
    schedule_hours,
    sortie_hours,
)
from hyplan.airports import Airport
from hyplan.exceptions import HyPlanRuntimeError, HyPlanValueError
from hyplan.flight_line import FlightLine
from hyplan.flight_patterns import racetrack
from hyplan.units import ureg
from hyplan.waypoint import Waypoint


def _random_graph(n, seed, one_way=()):
    """Direction-dependent random weights; items in *one_way* can't be reversed."""
    rng = random.Random(seed)
    G = nx.DiGraph()
    for name in ("HOME", "ALT"):
        G.add_node(name, nodetype="airport")
    ends = []
    for k in range(n):
        for end in ("start", "end"):
            G.add_node(f"L{k}_{end}", nodetype="item")
            ends.append(f"L{k}_{end}")
    for u in G.nodes:
        for v in G.nodes:
            if u == v:
                continue
            same_item = u in ends and u.rsplit("_", 1)[0] == v.rsplit("_", 1)[0]
            if same_item and u.endswith("_end") and int(u[1:].split("_")[0]) in one_way:
                continue
            G.add_edge(u, v, weight=rng.uniform(0.1, 1.0))
    return G


def _cost(G, nodes):
    return sum(G[u][v]["weight"] if G.has_edge(u, v) else 1e6
               for u, v in itertools.pairwise(nodes))


def _flat(items, start="HOME", end="ALT"):
    return [start, *(x for item in items for x in item), end]


def _all_moves(items):
    """Every 2-opt and or-opt neighbour, built the slow, obvious way."""
    n = len(items)
    for i in range(n):
        for j in range(i, n):
            run = items[i:j + 1]
            flipped = [(x, e) for e, x in reversed(run)]
            yield [*items[:i], *flipped, *items[j + 1:]]
            if j - i <= 2:
                rest = [*items[:i], *items[j + 1:]]
                for p in range(len(rest) + 1):
                    yield [*rest[:p], *run, *rest[p:]]
                    yield [*rest[:p], *flipped, *rest[p:]]


class TestReorder:

    @pytest.mark.parametrize("seed", range(20))
    def test_best_move_matches_exhaustive_search(self, seed):
        G = _random_graph(7, seed, one_way=(2, 5))
        items = [(f"L{k}_start", f"L{k}_end") for k in range(7)]
        for _ in range(4):
            before = _cost(G, _flat(items))
            best = min(_cost(G, _flat(m)) for m in _all_moves(items))
            move = _best_move(G, "HOME", items, "ALT")
            if best >= before - 1e-6:
                assert move is None
                return
            assert _cost(G, _flat(move)) == pytest.approx(best)
            items = move

    def test_one_way_items_are_never_reversed(self):
        G = _random_graph(8, 1, one_way=range(8))
        items = [(f"L{k}_start", f"L{k}_end") for k in range(8)]
        [[sortie]] = reorder_sorties(G, [[_flat(items)]])
        assert _cost(G, sortie) < _cost(G, _flat(items))
        assert all(entry.endswith("_start") for entry in sortie[1:-1:2])
        assert sorted(sortie[1:-1]) == sorted(_flat(items)[1:-1])

    def test_sortie_without_landing_is_unchanged(self):
        G = _random_graph(5, 3)
        sortie = _flat([(f"L{k}_start", f"L{k}_end") for k in range(5)])[:-1]
        assert reorder_sorties(G, [[sortie]]) == [[sortie]]


class TestFindViolations:
    G = nx.DiGraph()
    for _n in ("HOME", "ALT"):
        G.add_node(_n, nodetype="airport")
    for _k in "AB":
        G.add_node(f"{_k}_start", nodetype="item")
        G.add_node(f"{_k}_end", nodetype="item")
    for _u in list(G.nodes):
        for _v in list(G.nodes):
            if _u != _v:
                G.add_edge(_u, _v, weight=1.0)
    A = ("A_start", "A_end")
    B = ("B_start", "B_end")

    def check(self, schedule, **limits):
        values = {"max_endurance": 4, "max_daily": 8, "refuel_time": 0.5, "overhead": 0.25}
        return find_violations(self.G, schedule, Limits(**{**values, **limits}), "HOME", "HOME")

    def test_legal_schedule(self):
        day = [_flat([self.A], end="ALT"), _flat([self.B], "ALT", "HOME")]
        assert self.check([day]) == []

    @pytest.mark.parametrize("limits, expected", [
        ({"max_endurance": 3.2}, "endurance"),
        ({"max_daily": 6.9}, "daily limit"),  # 2 x 3.25 h + 0.5 h refueling = 7.0 h
        ({"max_days": 0}, "days"),
    ])
    def test_limits(self, limits, expected):
        day = [_flat([self.A], end="ALT"), _flat([self.B], "ALT", "HOME")]
        problems = self.check([day], **limits)
        assert problems
        assert all(expected in p for p in problems)

    @pytest.mark.parametrize("schedule, expected", [
        ([[_flat([A], end="ALT")]], "ends at ALT"),
        ([[_flat([A], "ALT", "HOME")]], "departs ALT"),
        ([[_flat([A], end="HOME")], [_flat([A], end="HOME")]], "more than once"),
    ])
    def test_structure(self, schedule, expected):
        assert any(expected in p for p in self.check(schedule))

    def test_impossible_leg(self):
        G = self.G.copy()
        G.remove_edge("A_end", "HOME")
        problems = find_violations(
            G, [[_flat([self.A], end="HOME")]], Limits(9, 9, 0, 0), "HOME", "HOME")
        assert any("can't be flown" in p for p in problems)


@pytest.fixture(scope="module")
def b200():
    return KingAirB200()


def _scattered(n, seed, km=25):
    rng = random.Random(seed)
    return [
        FlightLine.start_length_azimuth(
            lat1=34.3 + 1.5 * rng.random(), lon1=-120 + 1.8 * rng.random(),
            length=ureg.Quantity(km, "kilometer"), az=360 * rng.random(),
            altitude_msl=ureg.Quantity(20000, "feet"), site_name=f"L{k}")
        for k in range(n)
    ]


def _check(result, limits, takeoff="KSBA", home="KSBA"):
    """Re-derive the rules from the public result."""
    assert result["issues"] == []
    here, by_day = takeoff, {}
    for sortie in result["sorties"]:
        assert sortie.takeoff_airport.icao_code == here
        here = sortie.return_airport.icao_code
        assert sortie.estimated_time <= limits["max_endurance"] + 1e-6
        by_day.setdefault(sortie.day, []).append(sortie)
    assert here == home
    for day, sorties in by_day.items():
        assert sorties[-1].return_airport.icao_code == home
        hours = sum(s.estimated_time for s in sorties) + result["refuel_time"] * (len(sorties) - 1)
        assert hours == pytest.approx(result["daily_times"][day - 1])
        assert hours <= limits["max_daily_flight_time"] + 1e-6


LIMITS = {"max_endurance": 3.0, "max_daily_flight_time": 6.0}


class TestGreedyImprove:

    def test_never_longer_and_same_items_per_sortie(self, b200):
        sba = Airport("KSBA")
        gains = []
        for seed in range(3):
            lines = _scattered(14, seed)
            plain = greedy_optimize(b200, lines, [sba], sba, improve=False, **LIMITS)
            better = greedy_optimize(b200, lines, [sba], sba, **LIMITS)
            _check(better, LIMITS)
            gains.append(plain["total_time"] - better["total_time"])
            for a, b in zip(plain["sorties"], better["sorties"], strict=True):
                names = [{line.site_name.split("_")[0] for line in s.flight_sequence} for s in (a, b)]
                assert len(a.flight_sequence) == len(b.flight_sequence)
                assert names[0] == names[1]
        assert min(gains) >= -1e-9
        assert max(gains) > 0.01


class TestOptimizeRoute:

    @pytest.fixture(autouse=True)
    def _needs_ortools(self):
        pytest.importorskip("ortools")

    def test_beats_greedy_within_limits(self, b200):
        sba, bur = Airport("KSBA"), Airport("KBUR")
        lines = _scattered(16, 0)
        greedy = greedy_optimize(b200, lines, [sba, bur], sba, **LIMITS)
        best = optimize_route(b200, lines, [sba, bur], sba, time_limit=2, **LIMITS)
        assert best["method"] == "ortools"
        assert best["items_covered"] == greedy["items_covered"] == 16
        assert best["total_time"] < greedy["total_time"] - 0.05
        assert best["days_used"] <= greedy["days_used"]
        _check(best, LIMITS)

    def test_estimates_match_flight_plans(self, b200):
        sba, bur = Airport("KSBA"), Airport("KBUR")
        result = optimize_route(
            b200, _scattered(12, 2), [sba, bur], sba, time_limit=1, **LIMITS)
        for sortie, plan in zip(result["sorties"], plan_sorties(b200, result), strict=True):
            planned = plan["time_to_segment"].sum() / 60
            assert sortie.estimated_time - 0.25 == pytest.approx(planned, rel=0.002)

    def test_different_takeoff_and_return_airports(self, b200):
        sba, bur = Airport("KSBA"), Airport("KBUR")
        limits = {"max_endurance": 2.5, "max_daily_flight_time": 2.5}
        result = optimize_route(
            b200, _scattered(16, 4), [sba, bur], sba, bur, time_limit=2, **limits)
        assert result["days_used"] > 1
        assert result["items_covered"] == 16
        _check(result, limits, home="KBUR")

    def test_patterns_and_waypoints_fly_forward_in_wind(self, b200):
        sba = Airport("KSBA")
        alt = ureg.Quantity(20000, "feet")
        pattern = racetrack(
            center=(34.9, -119.3), heading=45.0, altitude=alt,
            leg_length=ureg.Quantity(15, "kilometer"), n_legs=2,
            offset=ureg.Quantity(6, "kilometer"))
        point = Waypoint(35.1, -119.0, 10.0, altitude_msl=alt, name="LOITER",
                         delay=ureg.Quantity(10, "minute"))
        items = [pattern, point, *_scattered(7, 5)]
        result = optimize_route(
            b200, items, [sba], sba, time_limit=1,
            wind_speed=ureg.Quantity(50, "knot"), wind_direction=270, **LIMITS)
        assert result["items_covered"] == len(items)
        assert pattern in result["flight_sequence"]
        assert point in result["flight_sequence"]
        _check(result, LIMITS)

    def test_flies_items_greedy_skips(self, b200):
        """A day limit that greedy can't meet with every item."""
        sba = Airport("KSBA")
        lines = _scattered(18, 1)
        limits = {"max_endurance": 2.5, "max_daily_flight_time": 2.5}
        greedy = greedy_optimize(b200, lines, [sba], sba, max_days=1, **limits)
        best = optimize_route(b200, lines, [sba], sba, max_days=1, time_limit=2, **limits)
        assert greedy["items_skipped"]
        assert best["items_covered"] >= greedy["items_covered"]
        assert best["days_used"] == 1
        assert best["total_time"] <= 2.5 + 1e-6

    def test_fewest_days(self, b200):
        """Greedy spills into a second day that isn't needed."""
        sba = Airport("KSBA")
        lines = _scattered(16, 0)
        full = optimize_route(b200, lines, [sba], sba, time_limit=2,
                              max_endurance=9, max_daily_flight_time=9)
        assert full["days_used"] == 1
        limit = full["total_time"] * 1.03
        limits = {"max_endurance": limit, "max_daily_flight_time": limit}
        greedy = greedy_optimize(b200, lines, [sba], sba, **limits)
        assert greedy["days_used"] == 2
        best = optimize_route(
            b200, lines, [sba], sba, time_limit=4, minimize="days", **limits)
        assert best["days_used"] == 1
        assert best["items_covered"] == 16
        _check(best, limits)

    def test_fewest_days_keeps_every_item(self, b200):
        """Lines that need two days still get two days."""
        sba, bur = Airport("KSBA"), Airport("KBUR")
        limits = {"max_endurance": 1.6, "max_daily_flight_time": 1.6}
        result = optimize_route(
            b200, _scattered(14, 4), [sba, bur], sba, bur, time_limit=2,
            minimize="days", **limits)
        assert result["days_used"] > 1
        assert result["items_covered"] == 14
        _check(result, limits, home="KBUR")

    def test_bad_minimize(self, b200):
        with pytest.raises(HyPlanValueError, match="minimize"):
            optimize_route(b200, _scattered(1, 0), [], Airport("KSBA"), minimize="cost")

    def test_illegal_solution_is_discarded(self, b200, monkeypatch, caplog):
        sba = Airport("KSBA")
        lines = _scattered(6, 0)

        def one_long_flight(G, initial, *args):
            keys = [key for _item, key in G.graph["item_keys"]]
            return [[_flat([(f"{k}_start", f"{k}_end") for k in keys], "KSBA", "KSBA")]]

        monkeypatch.setattr(fo, "solve_schedule", one_long_flight)
        limits = {"max_endurance": 1.5, "max_daily_flight_time": 1.5}
        with caplog.at_level("WARNING", logger="hyplan.flight_optimizer"):
            result = optimize_route(b200, lines, [sba], sba, **limits)
        assert result["method"] == "greedy"
        assert "Discarding" in caplog.text
        assert all(s.estimated_time <= 1.5 for s in result["sorties"])

    def test_duplicate_airports_are_ignored(self, b200):
        sba, bur = Airport("KSBA"), Airport("KBUR")
        result = optimize_route(
            b200, _scattered(16, 0), [sba, bur, Airport("KBUR")], sba, time_limit=2, **LIMITS)
        assert result["method"] == "ortools"
        assert result["items_covered"] == 16
        _check(result, LIMITS)

    def test_infinite_limits(self, b200):
        sba = Airport("KSBA")
        limits = {"max_endurance": float("inf"), "max_daily_flight_time": float("inf")}
        result = optimize_route(b200, _scattered(8, 0), [sba], sba, time_limit=0.5, **limits)
        assert result["items_covered"] == 8
        assert result["days_used"] == 1
        _check(result, limits)

    def test_illegal_greedy_schedule_is_replaced(self, b200, monkeypatch):
        """Greedy flies to a line it can't get home from; the solver skips it."""
        def line(lon, name):
            return FlightLine.start_length_azimuth(
                lat1=34.8, lon1=lon, length=ureg.Quantity(25, "kilometer"), az=90,
                altitude_msl=ureg.Quantity(20000, "feet"), site_name=name)

        cost = fo._CostModel
        arrival, departure, transit = cost.arrival, cost.departure, cost.transit

        def no_way_home(self, wp, airport):
            if wp.longitude > -119 and airport.icao_code == "KSBA":
                raise HyPlanValueError("unflyable")
            return arrival(self, wp, airport)

        def no_way_back(self, start, end):
            if start.wp.longitude > -119:
                raise HyPlanValueError("unflyable")
            return transit(self, start, end)

        def one_way_airport(self, airport, wp):
            if airport.icao_code == "KBUR":
                raise HyPlanValueError("unflyable")
            return departure(self, airport, wp)

        def no_ferry(self, start, end):
            raise HyPlanValueError("unflyable")

        monkeypatch.setattr(cost, "arrival", no_way_home)
        monkeypatch.setattr(cost, "transit", no_way_back)
        monkeypatch.setattr(cost, "departure", one_way_airport)
        monkeypatch.setattr(cost, "ferry", no_ferry)
        sba, bur = Airport("KSBA"), Airport("KBUR")
        args = (b200, [line(-119.8, "NEAR"), line(-118.5, "TRAP")], [sba, bur], sba)
        greedy = greedy_optimize(*args)
        assert any("without reaching the return airport" in m for m in greedy["issues"])
        result = optimize_route(*args, time_limit=0.5)
        assert result["method"] == "ortools"
        assert result["items_skipped"] == ["TRAP"]
        assert result["sorties"][-1].return_airport is sba
        assert len(result["issues"]) == 1

    def test_nothing_flyable(self, b200):
        sba = Airport("KSBA")
        result = optimize_route(b200, _scattered(2, 0), [sba], sba, max_endurance=0.1)
        assert result["items_covered"] == 0
        assert result["method"] == "greedy"
        assert len(result["issues"]) == 1

    def test_takeoff_time_is_kept_for_plans(self, b200):
        sba = Airport("KSBA")
        start = datetime.datetime(2026, 7, 1, 16, tzinfo=datetime.timezone.utc)
        result = optimize_route(
            b200, _scattered(3, 0), [sba], sba, takeoff_time=start, time_limit=0.5)
        assert result["planning_options"]["takeoff_time"] == start

    def test_bad_time_limit(self, b200):
        with pytest.raises(HyPlanValueError):
            optimize_route(b200, _scattered(1, 0), [], Airport("KSBA"), time_limit=0)


def test_missing_ortools_explains_how_to_install(b200, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "ortools", None)
    monkeypatch.setitem(sys.modules, "ortools.constraint_solver", None)
    with pytest.raises(HyPlanRuntimeError, match=r"hyplan\[routing\]"):
        optimize_route(b200, _scattered(1, 0), [], Airport("KSBA"))


def test_hours_helpers():
    G = _random_graph(2, 0)
    limits = Limits(9, 9, refuel_time=0.5, overhead=0.25)
    day = [_flat([("L0_start", "L0_end")]), _flat([("L1_start", "L1_end")], "ALT", "HOME")]
    flights = [sortie_hours(G, s, limits) for s in day]
    assert flights[0] == pytest.approx(_cost(G, day[0]) + 0.25)
    assert schedule_hours(G, [day], limits) == pytest.approx(sum(flights) + 0.5)
