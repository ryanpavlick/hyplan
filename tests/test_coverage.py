"""Tests for hyplan.coverage."""

import math

import pytest
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from hyplan import (
    box_around_polygon,
    greedy_optimize,
    optimize_flight_box,
    plan_sorties,
)
from hyplan.aircraft import KingAirB200
from hyplan.airports import Airport, initialize_data
from hyplan.coverage import _lay_out, _local_projection
from hyplan.exceptions import HyPlanValueError
from hyplan.geometry import transform_geometry
from hyplan.instruments import AVIRIS3, UAVSAR_Lband
from hyplan.units import ureg

ALTITUDE = ureg.Quantity(20000, "feet")
U_SHAPE = Polygon([
    (-120.0, 34.6), (-119.4, 34.6), (-119.4, 35.1), (-119.52, 35.1),
    (-119.52, 34.7), (-119.88, 34.7), (-119.88, 35.1), (-120.0, 35.1)])
# Long arms, and wider than it is tall, so the bounding rectangle runs across them.
TALL_U = Polygon([
    (-120.0, 34.6), (-119.3, 34.6), (-119.3, 35.15), (-119.42, 35.15),
    (-119.42, 34.68), (-119.88, 34.68), (-119.88, 35.15), (-120.0, 35.15)])
TRIANGLE = Polygon([(-120.0, 34.6), (-119.4, 34.7), (-119.8, 35.0)])
HOLED = Polygon(
    Point(-119.7, 34.9).buffer(0.25).exterior, [Point(-119.7, 34.9).buffer(0.13).exterior])
PARTS = MultiPolygon([
    Point(-119.9, 34.8).buffer(0.1), Point(-119.5, 35.0).buffer(0.1)])


@pytest.fixture(scope="module", autouse=True)
def init_airport_data():
    initialize_data(countries=["US"])


@pytest.fixture(scope="module")
def b200():
    return KingAirB200()


@pytest.fixture(scope="module")
def sba():
    return Airport("KSBA")


def _missed_fraction(area, lines, swath_m):
    """Fraction of the area outside every line's swath."""
    to_local, _ = _local_projection(area)
    local = transform_geometry(to_local, area)
    imaged = unary_union([
        transform_geometry(to_local, LineString([(f.lon1, f.lat1), (f.lon2, f.lat2)]))
        .buffer(swath_m / 2, cap_style="flat") for f in lines])
    return local.difference(imaged).area / local.area


class TestLayOut:
    SQUARE = Polygon([(-5000, -5000), (5000, -5000), (5000, 5000), (-5000, 5000)])

    def test_fewest_lines(self):
        # Three 4 km swaths 3 km apart span exactly 10 km.
        passes = _lay_out(self.SQUARE, 90, 4000, 3000, 0, 0)
        assert [p[0] for p in passes] == pytest.approx([-3000, 0, 3000])
        assert all(p[1:] == pytest.approx((-5000, 5000)) for p in passes)
        assert len(_lay_out(self.SQUARE, 90, 3990, 3000, 0, 0)) == 4

    def test_one_line_when_the_swath_is_wide_enough(self):
        [(offset, start, end)] = _lay_out(self.SQUARE, 0, 10000, 8000, 500, 0)
        assert offset == pytest.approx(0)
        assert (start, end) == pytest.approx((-5500, 5500))

    def test_gap_is_crossed_only_when_quicker(self):
        two = MultiPolygon([self.SQUARE, Polygon([(x + 30000, y) for x, y in self.SQUARE.exterior.coords])])
        assert len(_lay_out(two, 90, 10000, 8000, 0, max_gap_m=19000)) == 2
        assert len(_lay_out(two, 90, 10000, 8000, 0, max_gap_m=21000)) == 1


class TestOptimizeFlightBox:

    @pytest.mark.parametrize("area", [U_SHAPE, TRIANGLE, HOLED, PARTS], ids=["U", "triangle", "hole", "parts"])
    def test_whole_area_is_imaged(self, b200, sba, area):
        """In every direction, however awkward."""
        sensor = AVIRIS3()
        swath_m = sensor.swath_width(ALTITUDE).m_as("meter")
        for azimuth in (0, 37, 90, 128):
            result = optimize_flight_box(
                b200, sensor, ALTITUDE, area, sba, azimuths=[azimuth],
                end_margin=ureg.Quantity(0, "meter"),
                optimizer=lambda *args, **kwargs: {"total_time": 1, "days_used": 1, "items_skipped": []})
            assert _missed_fraction(area, result.lines, swath_m) < 1e-4
            assert result.azimuth == azimuth

    def test_beats_the_bounding_rectangle_direction(self, b200, sba):
        sensor = AVIRIS3()
        current = greedy_optimize(
            b200, box_around_polygon(sensor, ALTITUDE, TALL_U), [sba], sba)
        result = optimize_flight_box(
            b200, sensor, ALTITUDE, TALL_U, sba, optimizer=greedy_optimize)
        assert result.schedule["items_skipped"] == []
        assert result.schedule["total_time"] < 0.95 * current["total_time"]
        # Along the arms of the U.
        assert min(result.azimuth, 180 - result.azimuth) < 10
        scheduled = result.candidates.dropna(subset=["scheduled_hours"])
        assert result.schedule["total_time"] == scheduled["scheduled_hours"].min()
        assert len(plan_sorties(b200, result.schedule)) == len(result.schedule["sorties"])

    def test_wind_changes_estimates(self, b200, sba):
        args = (b200, AVIRIS3(), ALTITUDE, TRIANGLE, sba)
        calm = optimize_flight_box(*args, optimizer=greedy_optimize, azimuths=[90])
        windy = optimize_flight_box(
            *args, optimizer=greedy_optimize, azimuths=[90],
            wind_speed=ureg.Quantity(60, "knot"), wind_direction=270.0)
        assert windy.candidates["estimated_hours"][0] > calm.candidates["estimated_hours"][0]
        assert windy.schedule["planning_options"]["wind_direction"] == 270.0

    def test_higher_ground_needs_more_lines(self, b200, sba):
        args = (b200, AVIRIS3(), ALTITUDE, TRIANGLE, sba)
        low = optimize_flight_box(*args, optimizer=greedy_optimize, azimuths=[90])
        high = optimize_flight_box(*args, optimizer=greedy_optimize, azimuths=[90], ground_elevation=ureg.Quantity(2500, "meter"))
        assert len(high.lines) > len(low.lines)

    def test_layout_that_flies_everything_is_preferred(self, b200, sba):
        def skip_when_short(aircraft, lines, airports, takeoff_airport):
            east_west = abs(math.sin(math.radians(lines[0].az12.magnitude))) > 0.9
            return {
                "total_time": 1.0 if east_west else 5.0, "days_used": 1,
                "items_skipped": [lines[0].site_name] if east_west else []}
        result = optimize_flight_box(
            b200, AVIRIS3(), ALTITUDE, TRIANGLE, sba, azimuths=[0, 90], optimizer=skip_when_short)
        assert result.azimuth == 0
        assert result.candidates["skipped_km"][1] > 0

    def test_line_names_are_unique(self, b200, sba):
        result = optimize_flight_box(
            b200, AVIRIS3(), ALTITUDE, U_SHAPE, sba, azimuths=[90], box_name="U",
            optimizer=greedy_optimize)
        names = [line.site_name for line in result.lines]
        assert len(set(names)) == len(names)
        assert all(name.startswith("U_L") for name in names)

    def test_uses_ortools_when_installed(self, b200, sba):
        pytest.importorskip("ortools")
        args = (b200, AVIRIS3(), ALTITUDE, TALL_U, sba)
        limits = {"azimuths": [0, 90], "max_endurance": 1.6}
        greedy = optimize_flight_box(*args, optimizer=greedy_optimize, **limits)
        best = optimize_flight_box(*args, time_limit=2, **limits)
        assert best.schedule["method"] == "ortools"
        assert best.schedule["items_skipped"] == []
        assert best.schedule["total_time"] < greedy.schedule["total_time"]
        assert all(s.estimated_time <= 1.6 + 1e-6 for s in best.schedule["sorties"])

    def test_falls_back_to_greedy_without_ortools(self, b200, sba, monkeypatch, caplog):
        import sys
        monkeypatch.setitem(sys.modules, "ortools", None)
        monkeypatch.setitem(sys.modules, "ortools.constraint_solver", None)
        with caplog.at_level("INFO", logger="hyplan.coverage"):
            result = optimize_flight_box(
                b200, AVIRIS3(), ALTITUDE, TRIANGLE, sba, azimuths=[90], time_limit=2)
        assert result.schedule["method"] == "greedy"
        assert "hyplan[routing]" in caplog.text
        assert "Ignored without OR-Tools: time_limit" in caplog.text

    @pytest.mark.parametrize("change, message", [
        ({"instrument": UAVSAR_Lband()}, "centered"),
        ({"area": Point(0, 0)}, "area"),
        ({"overlap": 100}, "overlap"),
        ({"azimuths": []}, "azimuths"),
        ({"azimuth_step": 0}, "azimuth_step"),
        ({"ground_elevation": ALTITUDE}, "above"),
        ({"end_margin": ureg.Quantity(-1, "meter")}, "end_margin"),
    ])
    def test_bad_input(self, b200, sba, change, message):
        args = {
            "aircraft": b200, "instrument": AVIRIS3(), "altitude_msl": ALTITUDE,
            "area": TRIANGLE, "takeoff_airport": sba}
        with pytest.raises(HyPlanValueError, match=message):
            optimize_flight_box(**{**args, **change})
