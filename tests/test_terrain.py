"""Tests for hyplan.terrain (unit-testable parts, no network)."""

import os
import tempfile

import numpy as np
import pytest

from hyplan.terrain import _COS_TILT_MIN, clear_cache, get_cache_root

# ---------------------------------------------------------------------------
# Synthetic DEM helper
# ---------------------------------------------------------------------------

def _has_rasterio():
    try:
        import rasterio
        return True
    except ImportError:
        return False


def _write_synthetic_dem(filepath, lat_center, lon_center, elevation_func, size=100):
    """Write a small GeoTIFF DEM for testing.

    elevation_func(row, col) returns elevation in meters for each pixel.
    The raster covers ±(size*pixel_deg/2) degrees around (lat_center, lon_center).
    """
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import from_bounds

    pixel_deg = 0.001  # ~111m resolution
    x_min = lon_center - size * pixel_deg / 2
    x_max = lon_center + size * pixel_deg / 2
    y_min = lat_center - size * pixel_deg / 2
    y_max = lat_center + size * pixel_deg / 2

    raster = np.zeros((size, size), dtype=np.float32)
    for r in range(size):
        for c in range(size):
            raster[r, c] = elevation_func(r, c)

    transform = from_bounds(x_min, y_min, x_max, y_max, size, size)
    with rasterio.open(
        filepath, "w", driver="GTiff",
        height=size, width=size, count=1,
        dtype=raster.dtype, crs=CRS.from_epsg(4326),
        transform=transform,
    ) as dst:
        dst.write(raster, 1)


class TestGetCacheRoot:
    def test_default_path(self, monkeypatch):
        from pathlib import Path

        monkeypatch.delenv("HYPLAN_CACHE_ROOT", raising=False)
        root = get_cache_root()
        assert root == str(Path.home() / ".cache" / "hyplan")

    def test_custom_path(self):
        root = get_cache_root(custom_path="/tmp/custom_hyplan_cache")
        assert root == "/tmp/custom_hyplan_cache"

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("HYPLAN_CACHE_ROOT", "/tmp/env_cache")
        root = get_cache_root()
        assert root == "/tmp/env_cache"

    def test_custom_takes_precedence(self, monkeypatch):
        monkeypatch.setenv("HYPLAN_CACHE_ROOT", "/tmp/env_cache")
        root = get_cache_root(custom_path="/tmp/override")
        assert root == "/tmp/override"


class TestClearCache:
    def test_clear_nonexistent(self, monkeypatch):
        """Clearing a non-existent cache under tempdir should not raise."""
        nonexistent = os.path.join(tempfile.gettempdir(), "hyplan_test_nonexistent")
        monkeypatch.setenv("HYPLAN_CACHE_ROOT", nonexistent)
        clear_cache()  # Should not raise since dir doesn't exist

    def test_clear_existing(self, monkeypatch, tmp_path):
        """Should remove the cache directory."""
        cache_dir = tmp_path / "hyplan"
        cache_dir.mkdir()
        (cache_dir / "test.txt").write_text("data")
        monkeypatch.setenv("HYPLAN_CACHE_ROOT", str(cache_dir))
        # clear_cache checks that the path starts with tempdir
        # Since tmp_path is under tempdir, this should work
        # But the safety check requires startswith(tempfile.gettempdir())
        if str(cache_dir).startswith(tempfile.gettempdir()):
            clear_cache()
            assert not cache_dir.exists()

    def test_refuses_unsafe_path(self, monkeypatch):
        """Should refuse to clear a directory outside tempdir."""
        monkeypatch.setenv("HYPLAN_CACHE_ROOT", "/home/user/important_data")
        with pytest.raises(ValueError, match="unsafe"):
            clear_cache()


class TestConstants:
    def test_cos_tilt_min(self):
        assert _COS_TILT_MIN > 0
        assert _COS_TILT_MIN < 0.01


# ---------------------------------------------------------------------------
# DEMGrid
# ---------------------------------------------------------------------------

from hyplan.terrain import DEMGrid


class TestDEMGrid:
    def test_properties(self):
        arr = np.array([[100.0, 200.0], [300.0, 400.0]])
        dem = DEMGrid(
            array=arr,
            geotransform=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0),
            bounds=(0.0, -1.0, 2.0, 1.0),
        )
        assert dem.raster_min == 100.0
        assert dem.raster_max == 400.0
        assert dem.shape == (2, 2)
        assert dem.nodata is None

    def test_frozen(self):
        dem = DEMGrid(
            array=np.zeros((2, 2)),
            geotransform=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0),
            bounds=(0.0, -1.0, 2.0, 1.0),
        )
        with pytest.raises(AttributeError):
            dem.nodata = -9999.0


# ---------------------------------------------------------------------------
# DEM loading
# ---------------------------------------------------------------------------

from hyplan.terrain import load_dem


class TestLoadDEM:
    @pytest.fixture
    def flat_dem_path(self, tmp_path):
        if not _has_rasterio():
            pytest.skip("rasterio not available")
        path = str(tmp_path / "flat.tif")
        _write_synthetic_dem(path, 35.0, -111.0, lambda r, c: 500.0)
        return path

    def test_returns_demgrid(self, flat_dem_path):
        dem = load_dem(flat_dem_path)
        assert isinstance(dem, DEMGrid)
        assert dem.shape == (100, 100)
        assert dem.raster_min == pytest.approx(500.0)
        assert dem.raster_max == pytest.approx(500.0)

    def test_geotransform_valid(self, flat_dem_path):
        dem = load_dem(flat_dem_path)
        gt = dem.geotransform
        assert len(gt) == 6
        # pixel width should be positive, pixel height negative (north-up)
        assert gt[1] > 0
        assert gt[5] < 0


# ---------------------------------------------------------------------------
# Elevation sampling
# ---------------------------------------------------------------------------

from hyplan.terrain import get_elevations, get_elevations_from_grid


class TestGetElevations:
    @pytest.fixture
    def gradient_dem_path(self, tmp_path):
        if not _has_rasterio():
            pytest.skip("rasterio not available")
        path = str(tmp_path / "gradient.tif")
        # Elevation = 1000 + col*10 (increases eastward)
        _write_synthetic_dem(path, 35.0, -111.0, lambda r, c: 1000.0 + c * 10.0)
        return path

    def test_flat_dem_returns_constant(self, tmp_path):
        if not _has_rasterio():
            pytest.skip("rasterio not available")
        path = str(tmp_path / "flat.tif")
        _write_synthetic_dem(path, 35.0, -111.0, lambda r, c: 750.0)
        lats = np.array([35.0, 35.01, 34.99])
        lons = np.array([-111.0, -111.01, -110.99])
        elevs = get_elevations(lats, lons, path)
        np.testing.assert_allclose(elevs, 750.0, atol=1.0)

    def test_gradient_dem_increases_eastward(self, gradient_dem_path):
        lats = np.array([35.0, 35.0])
        # West and east of center
        lons = np.array([-111.03, -110.97])
        elevs = get_elevations(lats, lons, gradient_dem_path)
        assert elevs[1] > elevs[0]  # east is higher

    def test_from_grid_matches_from_file(self, gradient_dem_path):
        dem = load_dem(gradient_dem_path)
        lats = np.array([35.0, 35.01])
        lons = np.array([-111.0, -111.01])
        from_file = get_elevations(lats, lons, gradient_dem_path)
        from_grid = get_elevations_from_grid(lats, lons, dem)
        np.testing.assert_array_equal(from_file, from_grid)


class TestPixelSampling:
    """The geotransform origin is the top-left pixel corner: sampling must
    use floor(), not round(), or the grid is shifted by half a pixel."""

    @pytest.fixture
    def labeled_dem_path(self, tmp_path):
        """3×3 DEM over lon [0, 0.003], lat [0, 0.003]; pixel (r, c) = 10r + c."""
        if not _has_rasterio():
            pytest.skip("rasterio not available")
        import rasterio
        from rasterio.crs import CRS
        from rasterio.transform import from_bounds

        path = str(tmp_path / "labeled.tif")
        raster = np.array(
            [[0.0, 1.0, 2.0], [10.0, 11.0, 12.0], [20.0, 21.0, 22.0]],
            dtype=np.float32,
        )
        transform = from_bounds(0.0, 0.0, 0.003, 0.003, 3, 3)
        with rasterio.open(
            path, "w", driver="GTiff",
            height=3, width=3, count=1,
            dtype=raster.dtype, crs=CRS.from_epsg(4326),
            transform=transform,
        ) as dst:
            dst.write(raster, 1)
        return path

    def test_pixel_center_samples_own_pixel(self, labeled_dem_path):
        # Center of pixel (row 1, col 1): lon 0.0015, lat 0.0015
        elev = get_elevations(np.array([0.0015]), np.array([0.0015]), labeled_dem_path)
        assert elev[0] == 11.0

    def test_point_near_pixel_edges_samples_own_pixel(self, labeled_dem_path):
        # Just inside the left edge of pixel (1, 1)
        elev = get_elevations(np.array([0.0015]), np.array([0.0010001]), labeled_dem_path)
        assert elev[0] == 11.0
        # 90% across pixel (1, 1) toward its right/bottom edges: round()
        # would shift to pixel (2, 2); floor() stays in (1, 1).
        elev = get_elevations(np.array([0.0011]), np.array([0.0019]), labeled_dem_path)
        assert elev[0] == 11.0
        # 75% across pixel (0, 0): round() would shift to pixel (1, 1).
        elev = get_elevations(np.array([0.00225]), np.array([0.00075]), labeled_dem_path)
        assert elev[0] == 0.0


# ---------------------------------------------------------------------------
# DEM merge
# ---------------------------------------------------------------------------

from hyplan.terrain import merge_tiles


class TestMergeTiles:
    def test_merge_single_tile(self, tmp_path):
        if not _has_rasterio():
            pytest.skip("rasterio not available")
        tile_path = str(tmp_path / "tile.tif")
        _write_synthetic_dem(tile_path, 35.0, -111.0, lambda r, c: 500.0, size=50)
        out_path = str(tmp_path / "merged.tif")
        merge_tiles(out_path, [tile_path])
        assert os.path.exists(out_path)
        dem = load_dem(out_path)
        assert dem.raster_min == pytest.approx(500.0)

    def test_merge_empty_raises(self):
        with pytest.raises(Exception):
            merge_tiles("/tmp/out.tif", [])


# ---------------------------------------------------------------------------
# Ray-terrain intersection
# ---------------------------------------------------------------------------

from hyplan.terrain import ray_terrain_intersection


class TestRayTerrainIntersection:
    @pytest.fixture
    def flat_dem_path(self, tmp_path):
        if not _has_rasterio():
            pytest.skip("rasterio not available")
        path = str(tmp_path / "flat500.tif")
        _write_synthetic_dem(path, 35.0, -111.0, lambda r, c: 500.0, size=200)
        return path

    def test_nadir_ray_hits_ground(self, flat_dem_path):
        """Straight-down ray from 5000m should hit the 500m surface."""
        lat0 = np.array([35.0])
        lon0 = np.array([-111.0])
        az = np.array([0.0])
        tilt = np.array([0.0])  # nadir = 0 tilt
        ilat, ilon, ialt = ray_terrain_intersection(
            lat0, lon0, 5000.0, az, tilt, precision=5.0, dem_file=flat_dem_path,
        )
        assert not np.isnan(ilat[0])
        assert ialt[0] == pytest.approx(500.0, abs=10.0)
        # Should be close to observer position for nadir
        assert abs(ilat[0] - 35.0) < 0.01
        assert abs(ilon[0] - (-111.0)) < 0.01

    def test_off_nadir_displaces_intersection(self, flat_dem_path):
        """Off-nadir ray should intersect ground displaced from observer."""
        lat0 = np.array([35.0])
        lon0 = np.array([-111.0])
        az = np.array([0.0])  # north
        tilt = np.array([45.0])  # 45 deg off-nadir
        ilat, ilon, ialt = ray_terrain_intersection(
            lat0, lon0, 5000.0, az, tilt, precision=5.0, dem_file=flat_dem_path,
        )
        assert not np.isnan(ilat[0])
        # Intersection should be north of observer
        assert ilat[0] > 35.0

    def test_batch_multiple_observers(self, flat_dem_path):
        """Multiple simultaneous observers should all find intersections."""
        n = 5
        lat0 = np.full(n, 35.0)
        lon0 = np.full(n, -111.0)
        az = np.linspace(0, 180, n)
        tilt = np.full(n, 30.0)
        ilat, ilon, ialt = ray_terrain_intersection(
            lat0, lon0, 5000.0, az, tilt, precision=5.0, dem_file=flat_dem_path,
        )
        assert ilat.shape == (n,)
        assert not np.any(np.isnan(ilat))

    def test_invalid_tilt_raises(self):
        with pytest.raises(Exception):
            ray_terrain_intersection(
                np.array([35.0]), np.array([-111.0]), 5000.0,
                np.array([0.0]), np.array([91.0]),
            )


# ---------------------------------------------------------------------------
# Surface normals
# ---------------------------------------------------------------------------

from hyplan.terrain import surface_normal_at


class TestSurfaceNormalAt:
    @pytest.fixture
    def flat_dem_path(self, tmp_path):
        if not _has_rasterio():
            pytest.skip("rasterio not available")
        path = str(tmp_path / "flat.tif")
        _write_synthetic_dem(path, 35.0, -111.0, lambda r, c: 500.0)
        return path

    @pytest.fixture
    def sloped_dem_path(self, tmp_path):
        if not _has_rasterio():
            pytest.skip("rasterio not available")
        path = str(tmp_path / "slope.tif")
        _write_synthetic_dem(path, 35.0, -111.0, lambda r, c: 500.0 + c * 30.0)
        return path

    def test_flat_terrain_vertical_normal(self, flat_dem_path):
        normals = surface_normal_at(
            np.array([35.0]), np.array([-111.0]), flat_dem_path,
        )
        assert normals.shape == (1, 3)
        # Should be approximately [0, 0, 1]
        assert normals[0, 2] == pytest.approx(1.0, abs=0.01)
        assert abs(normals[0, 0]) < 0.01
        assert abs(normals[0, 1]) < 0.01

    def test_sloped_terrain_tilted_normal(self, sloped_dem_path):
        normals = surface_normal_at(
            np.array([35.0]), np.array([-111.0]), sloped_dem_path,
        )
        # East-facing slope: normal should have negative east component
        # (normal points away from the rising surface)
        assert normals[0, 0] < -0.01

    def test_unit_vector(self, flat_dem_path):
        lats = np.array([35.0, 35.01, 34.99])
        lons = np.array([-111.0, -111.01, -110.99])
        normals = surface_normal_at(lats, lons, flat_dem_path)
        magnitudes = np.sqrt(np.sum(normals ** 2, axis=1))
        np.testing.assert_allclose(magnitudes, 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# terrain_elevation_along_track
# ---------------------------------------------------------------------------

from hyplan.flight_line import FlightLine
from hyplan.terrain import terrain_elevation_along_track
from hyplan.units import ureg


class TestTerrainElevationAlongTrack:
    @pytest.fixture
    def flat_dem_path(self, tmp_path):
        if not _has_rasterio():
            pytest.skip("rasterio not available")
        path = str(tmp_path / "flat_track.tif")
        _write_synthetic_dem(path, 35.0, -111.0, lambda r, c: 500.0, size=200)
        return path

    @pytest.fixture
    def sloped_dem_path(self, tmp_path):
        if not _has_rasterio():
            pytest.skip("rasterio not available")
        path = str(tmp_path / "sloped_track.tif")
        # Elevation ramps from 100 to ~1090 across rows (north to south)
        _write_synthetic_dem(path, 35.0, -111.0, lambda r, c: 100.0 + r * 10.0, size=200)
        return path

    @pytest.fixture
    def flight_line_ns(self):
        """A short north-south flight line near the DEM center."""
        return FlightLine.start_length_azimuth(
            lat1=35.02, lon1=-111.0,
            length=ureg.Quantity(5000, "meter"),
            az=180,
            altitude_msl=ureg.Quantity(20000, "feet"),
            site_name="NS_line",
        )

    def test_flat_dem_returns_constant(self, flat_dem_path, flight_line_ns):
        result = terrain_elevation_along_track(flight_line_ns, flat_dem_path)
        assert isinstance(result, dict)
        assert set(result.keys()) == {"min", "mean", "max"}
        assert result["min"] == pytest.approx(500.0, abs=5.0)
        assert result["max"] == pytest.approx(500.0, abs=5.0)
        assert result["mean"] == pytest.approx(500.0, abs=5.0)

    def test_sloped_dem_min_less_than_max(self, sloped_dem_path, flight_line_ns):
        result = terrain_elevation_along_track(flight_line_ns, sloped_dem_path)
        assert result["min"] < result["max"]
        assert result["min"] <= result["mean"] <= result["max"]

    def test_custom_precision(self, flat_dem_path, flight_line_ns):
        result = terrain_elevation_along_track(flight_line_ns, flat_dem_path, precision=50.0)
        assert isinstance(result, dict)
        assert result["min"] == pytest.approx(500.0, abs=5.0)


# ---------------------------------------------------------------------------
# terrain_aspect_azimuth
# ---------------------------------------------------------------------------

from shapely.geometry import box

from hyplan.terrain import terrain_aspect_azimuth


class TestTerrainAspectAzimuth:
    @pytest.fixture
    def east_slope_dem_path(self, tmp_path):
        """DEM that slopes upward to the east with quadratic curvature.

        Uses c**2 so that gradient magnitude increases eastward, ensuring
        the 25th-percentile threshold in terrain_aspect_azimuth retains
        the majority of pixels (those with the strongest eastward gradient).
        """
        if not _has_rasterio():
            pytest.skip("rasterio not available")
        path = str(tmp_path / "east_slope.tif")
        _write_synthetic_dem(
            path, 35.0, -111.0,
            lambda r, c: 500.0 + (c ** 2) * 0.1,
            size=100,
        )
        return path

    @pytest.fixture
    def south_slope_dem_path(self, tmp_path):
        """DEM that slopes upward to the south with quadratic curvature.

        In a north-up raster, rows increase southward, so row-increasing
        elevation means the surface rises toward the south.  The quadratic
        term ensures varying gradient magnitudes across the raster.
        """
        if not _has_rasterio():
            pytest.skip("rasterio not available")
        path = str(tmp_path / "south_slope.tif")
        _write_synthetic_dem(
            path, 35.0, -111.0,
            lambda r, c: 500.0 + (r ** 2) * 0.1,
            size=100,
        )
        return path

    @pytest.fixture
    def survey_polygon(self):
        """Small polygon around the DEM center."""
        return box(-111.02, 34.98, -110.98, 35.02)

    def test_east_slope_downslope_points_west(self, east_slope_dem_path, survey_polygon):
        """Surface rises eastward, so downslope should point roughly west (~270)."""
        azimuth = terrain_aspect_azimuth(survey_polygon, dem_file=east_slope_dem_path)
        assert isinstance(azimuth, float)
        # West is 270, allow some tolerance
        assert 240.0 < azimuth < 300.0, f"Expected ~270 but got {azimuth}"

    def test_south_slope_downslope_points_north(self, south_slope_dem_path, survey_polygon):
        """Surface rises southward (rows increase), so downslope should point roughly north (~0/360)."""
        azimuth = terrain_aspect_azimuth(survey_polygon, dem_file=south_slope_dem_path)
        assert isinstance(azimuth, float)
        # North is 0/360, so azimuth should be close to 0 or 360
        assert azimuth < 30.0 or azimuth > 330.0, f"Expected ~0/360 but got {azimuth}"

    def test_returns_float_in_range(self, east_slope_dem_path, survey_polygon):
        azimuth = terrain_aspect_azimuth(survey_polygon, dem_file=east_slope_dem_path)
        assert 0.0 <= azimuth < 360.0

    def test_metric_diagonal_slope_at_high_latitude(self, tmp_path):
        """Downslope toward metric northeast at 60°N returns ~45°.

        A degree of longitude at 60°N spans half the distance of a degree
        of latitude.  Without the cos(lat) correction on the east-west
        gradient the dominant aspect is biased toward N-S (~27° here).
        """
        if not _has_rasterio():
            pytest.skip("rasterio not available")
        path = str(tmp_path / "ne_slope.tif")
        # Metric pixel sizes at 60°N: east-west ≈ half of north-south
        h = 0.001 * 111_320.0          # m per pixel, north-south
        w = h * np.cos(np.radians(60.0))  # m per pixel, east-west
        # z = s*(r*h - c*w)^3: gradient direction is constant (ascent
        # toward metric southwest, downslope toward northeast at 45°)
        # while its magnitude varies, so the 25th-percentile filter in
        # terrain_aspect_azimuth keeps the strongly sloped pixels.
        s = 1e-9
        _write_synthetic_dem(
            path, 60.0, 10.0,
            lambda r, c: s * (r * h - c * w) ** 3,
            size=100,
        )
        azimuth = terrain_aspect_azimuth(box(9.98, 59.98, 10.02, 60.02), dem_file=path)
        assert azimuth == pytest.approx(45.0, abs=3.0)


# ---------------------------------------------------------------------------
# DEM download failures must not be cached
# ---------------------------------------------------------------------------

class TestGenerateDemfileFailures:
    WEST = "Copernicus_DSM_COG_10_N38_00_W107_00_DEM"
    EAST = "Copernicus_DSM_COG_10_N38_00_W106_00_DEM"
    LATS = np.array([38.5, 38.6])
    LONS = np.array([-106.3, -105.7])  # spans both tiles

    @pytest.fixture
    def cache(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HYPLAN_CACHE_ROOT", str(tmp_path))
        localdem = tmp_path / "localdem"
        localdem.mkdir()
        (localdem / "tileList.txt").write_text(f"{self.WEST}\n{self.EAST}\n")
        return tmp_path

    def _fake_download(self, calls, fail=()):
        def download(path, url, **kwargs):
            tile = os.path.basename(path)[:-len(".tif")]
            calls.append(tile)
            if tile in fail:
                raise OSError("503 Service Unavailable")
            west = tile == self.WEST
            _write_synthetic_dem(
                path, 38.5, -106.5 if west else -105.5,
                lambda r, c: 1000.0 if west else 4000.0, size=1000,
            )
        return download

    def test_failed_tile_raises_then_retry_recovers(self, cache, monkeypatch):
        from hyplan.exceptions import HyPlanRuntimeError
        from hyplan.terrain import generate_demfile, get_elevations

        calls = []
        monkeypatch.setattr(
            "hyplan.terrain.io.download_file", self._fake_download(calls, fail={self.EAST}))
        with pytest.raises(HyPlanRuntimeError, match=self.EAST):
            generate_demfile(self.LATS, self.LONS)
        assert not list((cache / "dem_cache").iterdir())

        calls.clear()
        monkeypatch.setattr("hyplan.terrain.io.download_file", self._fake_download(calls))
        dem = generate_demfile(self.LATS, self.LONS)
        assert calls == [self.EAST]  # the good tile was kept
        np.testing.assert_allclose(get_elevations(self.LATS, self.LONS, dem), [1000, 4000])

    def test_corrupt_tile_raises_and_is_removed(self, cache, monkeypatch):
        from hyplan.exceptions import HyPlanRuntimeError
        from hyplan.terrain import generate_demfile

        corrupt = cache / "localdem" / f"{self.EAST}.tif"
        corrupt.write_bytes(b"not a tiff")
        monkeypatch.setattr("hyplan.terrain.io.download_file", self._fake_download([]))
        with pytest.raises(HyPlanRuntimeError, match=self.EAST):
            generate_demfile(self.LATS, self.LONS)
        assert not corrupt.exists()

    def test_dem_cached_by_older_version_is_ignored(self, cache, monkeypatch):
        from hyplan.terrain import generate_demfile

        old = cache / "dem_cache" / "38.40_-106.40_38.70_-105.60.tif"
        old.parent.mkdir()
        old.write_bytes(b"possibly partial")
        monkeypatch.setattr("hyplan.terrain.io.download_file", self._fake_download([]))
        assert generate_demfile(self.LATS, self.LONS) != str(old)

    def test_interrupted_merge_leaves_no_file(self, tmp_path, monkeypatch):
        from hyplan.exceptions import HyPlanRuntimeError

        tile = str(tmp_path / "tile.tif")
        _write_synthetic_dem(tile, 34.0, -118.0, lambda r, c: 1.0)
        out = tmp_path / "out" / "merged.tif"
        out.parent.mkdir()

        def boom(*args):
            raise OSError("disk full")
        monkeypatch.setattr("hyplan.terrain.io.os.replace", boom)
        with pytest.raises(HyPlanRuntimeError):
            merge_tiles(str(out), [tile])
        assert not list(out.parent.iterdir())


class TestMinMaxElevationsInPolygon:
    @pytest.fixture
    def dem(self, tmp_path):
        # 0.1 deg square around (34, -118): 100 m, with a peak in the NW corner.
        path = str(tmp_path / "peak.tif")
        _write_synthetic_dem(
            path, 34.0, -118.0, lambda r, c: 3000.0 if r < 10 and c < 10 else 100.0)
        return path

    def test_polygon_limits_the_search(self, dem):
        from shapely.geometry import box

        from hyplan.terrain import get_min_max_elevations

        assert get_min_max_elevations(dem) == (100.0, 3000.0)
        assert get_min_max_elevations(dem, box(-118.01, 33.99, -117.99, 34.01)) == (100.0, 100.0)
        assert get_min_max_elevations(dem, box(-118.2, 33.9, -117.99, 34.2)) == (100.0, 3000.0)
        # Smaller than a pixel still samples the pixel it touches.
        assert get_min_max_elevations(
            dem, box(-118.0453, 34.0452, -118.0452, 34.0453)) == (3000.0, 3000.0)

    def test_ignores_nodata_and_raises_when_empty(self, tmp_path):
        import rasterio
        from shapely.geometry import box

        from hyplan.exceptions import HyPlanValueError
        from hyplan.terrain import get_min_max_elevations

        path = str(tmp_path / "nodata.tif")
        _write_synthetic_dem(path, 34.0, -118.0, lambda r, c: -9999.0 if c < 50 else 250.0)
        with rasterio.open(path, "r+") as ds:
            ds.nodata = -9999.0
        assert get_min_max_elevations(path, box(-118.02, 33.99, -117.98, 34.01)) == (250.0, 250.0)
        for empty in (box(-118.04, 33.99, -118.01, 34.01), box(10, 10, 11, 11)):
            with pytest.raises(HyPlanValueError, match="no valid elevations"):
                get_min_max_elevations(path, empty)
