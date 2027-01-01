"""Tests for hyplan.planning.validation."""

import numpy as np
import pytest

from hyplan import (
    compute_flight_plan,
    greedy_optimize,
    plan_sorties,
    validate_flight_plan,
)
from hyplan.aircraft import KingAirB200
from hyplan.airports import Airport, initialize_data
from hyplan.exceptions import HyPlanValueError
from hyplan.flight_line import FlightLine
from hyplan.units import ureg


@pytest.fixture(scope="module", autouse=True)
def init_airport_data():
    initialize_data(countries=["US"])


@pytest.fixture(scope="module")
def sba():
    return Airport("KSBA")


@pytest.fixture(scope="module")
def b200():
    return KingAirB200()


def _line(i=0, altitude_ft=20000, length_km=40):
    return FlightLine.start_length_azimuth(
        lat1=34.8 + i * 0.05, lon1=-119.5, length=ureg.Quantity(length_km, "kilometer"),
        az=90, altitude_msl=ureg.Quantity(altitude_ft, "feet"), site_name=f"V{i}")


@pytest.fixture(scope="module")
def plan(b200, sba):
    return compute_flight_plan(b200, [_line()], sba, sba)


def _write_dem(path, elevation, bounds=(-121.0, 34.0, -118.0, 36.0), nodata=None):
    """Write a DEM whose elevation(lats, lons) gives meters."""
    import rasterio
    from rasterio.transform import from_origin

    west, south, east, north = bounds
    px = 0.005
    n_rows, n_cols = round((north - south) / px), round((east - west) / px)
    lons = west + (np.arange(n_cols) + 0.5) * px
    lats = north - (np.arange(n_rows) + 0.5) * px
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    data = np.broadcast_to(elevation(lat_grid, lon_grid), lat_grid.shape).astype("float32")
    with rasterio.open(
        path, "w", driver="GTiff", height=n_rows, width=n_cols, count=1, dtype="float32",
        crs="EPSG:4326", transform=from_origin(west, north, px, px), nodata=nodata,
    ) as dst:
        dst.write(data, 1)
    return str(path)


def _codes(issues):
    return [i.code for i in issues]


class TestLimits:
    def test_good_plan_has_no_issues(self, plan, b200):
        assert validate_flight_plan(plan, b200) == []

    def test_endurance_and_reserve(self, plan, b200):
        hours = plan["time_to_segment"].sum() / 60
        assert _codes(validate_flight_plan(plan, b200, max_endurance=hours - 0.1)) == ["endurance"]
        assert validate_flight_plan(plan, b200, max_endurance=hours + 0.1) == []
        issues = validate_flight_plan(plan, b200, max_endurance=hours + 0.1, reserve=0.5)
        assert _codes(issues) == ["endurance"]
        assert "reserve" in issues[0].message

    def test_service_ceiling(self, b200, sba):
        high = compute_flight_plan(b200, [_line(altitude_ft=45000)], sba, sba)
        issues = validate_flight_plan(high, b200)
        assert _codes(issues) == ["service_ceiling"]
        assert "flight_line" in set(high.loc[issues[0].segments, "segment_type"])

    def test_compute_flight_plan_warns_over_endurance(self, b200, sba, caplog):
        lines = [_line(i % 10, length_km=150) for i in range(25)]
        with caplog.at_level("WARNING", logger="hyplan.planning"):
            compute_flight_plan(b200, lines[:1], sba, sba)
            assert "endurance" not in caplog.text
            compute_flight_plan(b200, lines, sba, sba)
            assert "endurance" in caplog.text
            caplog.clear()
            compute_flight_plan(b200, lines, sba, sba, validate=False)
        assert "endurance" not in caplog.text

    def test_rejects_combined_sorties(self, b200, sba):
        import pandas as pd

        result = greedy_optimize(
            b200, [_line(i, length_km=80) for i in range(12)], [sba], sba,
            max_endurance=3, max_daily_flight_time=3, max_days=5)
        plans = plan_sorties(b200, result)
        assert len(plans) > 1
        assert all(validate_flight_plan(p, b200, max_endurance=3) == [] for p in plans)
        with pytest.raises(HyPlanValueError, match="separately"):
            validate_flight_plan(pd.concat(plans), b200)


class TestTerrain:
    def test_clear_terrain(self, plan, b200, tmp_path):
        dem = _write_dem(tmp_path / "flat.tif", lambda lat, lon: 0.0)
        assert validate_flight_plan(plan, b200, dem_file=dem) == []

    def test_ridge_under_the_line(self, plan, b200, tmp_path):
        # 20,000 ft is 6096 m; a 5900 m ridge leaves about 640 ft.
        dem = _write_dem(
            tmp_path / "ridge.tif",
            lambda lat, lon: np.where((lon > -119.3) & (lon < -119.28), 5900.0, 0.0))
        issues = validate_flight_plan(plan, b200, dem_file=dem)
        assert _codes(issues) == ["terrain_clearance"]
        assert "lowest clearance is 64" in issues[0].message
        assert "flight_line" in set(plan.loc[issues[0].segments, "segment_type"])
        assert validate_flight_plan(
            plan, b200, dem_file=dem, min_terrain_clearance=ureg.Quantity(500, "foot")) == []

    def test_terrain_near_airport_is_exempt(self, plan, b200, sba, tmp_path):
        def hill(lat, lon):
            near = np.hypot(lat - sba.latitude, (lon - sba.longitude) * 0.82) < 0.04
            return np.where(near, 1500.0, 0.0)
        dem = _write_dem(tmp_path / "hill.tif", hill)
        assert validate_flight_plan(plan, b200, dem_file=dem) == []
        issues = validate_flight_plan(
            plan, b200, dem_file=dem, airport_radius=ureg.Quantity(0, "nautical_mile"))
        assert "terrain_clearance" in _codes(issues)

    def test_missing_coverage_is_reported(self, plan, b200, tmp_path):
        small = _write_dem(
            tmp_path / "small.tif", lambda lat, lon: 0.0, bounds=(-120.0, 34.2, -119.3, 35.0))
        assert _codes(validate_flight_plan(plan, b200, dem_file=small)) == ["terrain_not_checked"]

    def test_nodata_is_reported(self, plan, b200, tmp_path):
        dem = _write_dem(
            tmp_path / "void.tif",
            lambda lat, lon: np.where(lon > -119.3, -9999.0, 0.0), nodata=-9999.0)
        assert _codes(validate_flight_plan(plan, b200, dem_file=dem)) == ["terrain_not_checked"]

    def test_no_tiles_anywhere_is_reported(self, plan, b200, monkeypatch):
        """Copernicus has no tiles over open ocean."""
        def no_tiles(lats, lons):
            raise FileNotFoundError("No DEM tiles available for the specified area.")
        monkeypatch.setattr("hyplan.terrain.generate_demfile", no_tiles)
        [issue] = validate_flight_plan(plan, b200, check_terrain=True)
        assert issue.code == "terrain_not_checked"
        assert "flight_line" in set(plan.loc[issue.segments, "segment_type"])

    def test_check_terrain_downloads_dem(self, plan, b200, tmp_path, monkeypatch):
        dem = _write_dem(tmp_path / "flat.tif", lambda lat, lon: 0.0)
        calls = []
        monkeypatch.setattr(
            "hyplan.terrain.generate_demfile", lambda lats, lons: calls.append(1) or dem)
        assert validate_flight_plan(plan, b200) == []
        assert not calls
        assert validate_flight_plan(plan, b200, check_terrain=True) == []
        assert calls
