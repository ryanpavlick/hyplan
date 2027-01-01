"""Tests for hyplan.exports module."""

import datetime
import os
import re
from pathlib import Path

import pytest

# geomag is part of the [mag] extra; the magnetic-declination tests below
# require it but the rest of this file does not. Gate the dependent class
# rather than failing collection in a base install.
try:
    import geomag
    HAS_GEOMAG = True
except ImportError:  # pragma: no cover
    HAS_GEOMAG = False

from hyplan import KingAirB200, compute_flight_plan
from hyplan.airports import Airport, initialize_data
from hyplan.exports import (
    extract_waypoints,
    generate_wp_names,
    to_er2_csv,
    to_excel,
    to_foreflight_csv,
    to_gpx,
    to_honeywell_fms,
    to_icartt,
    to_kml,
    to_pilot_excel,
    to_trackair,
    to_txt,
)
from hyplan.flight_line import FlightLine
from hyplan.geometry import (
    dd_to_ddm,
    dd_to_ddms,
    dd_to_foreflight_oneline,
    dd_to_nddmm,
    magnetic_declination,
    true_to_magnetic,
)
from hyplan.instruments import AVIRIS3
from hyplan.units import ureg
from hyplan.waypoint import Waypoint

# -------------------------------------------------------------------------
# Coordinate formatting
# -------------------------------------------------------------------------

class TestCoordinateFormatting:

    def test_dd_to_ddm(self):
        lat_s, lon_s = dd_to_ddm(34.4035, -118.0575)
        assert lat_s == "34 24.21"
        assert lon_s == "-118 03.45"

    def test_dd_to_ddms(self):
        lat_s, lon_s = dd_to_ddms(34.4035, -118.0575)
        assert "34 24" in lat_s
        assert "118 03" in lon_s

    def test_dd_to_nddmm(self):
        lat_s, lon_s = dd_to_nddmm(34.4035, -118.0575)
        assert lat_s.startswith("N34")
        assert lon_s.startswith("W118")

    def test_dd_to_nddmm_southern(self):
        lat_s, _ = dd_to_nddmm(-34.0, 0.0)
        assert lat_s.startswith("S")

    def test_dd_to_nddmm_eastern(self):
        _, lon_s = dd_to_nddmm(0.0, 118.0)
        assert lon_s.startswith("E")

    def test_dd_to_foreflight_oneline(self):
        result = dd_to_foreflight_oneline(34.4035, -118.0575)
        assert result.startswith("N")
        assert "/W" in result


# -------------------------------------------------------------------------
# Magnetic declination
# -------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_GEOMAG, reason="geomag not installed (install with [mag] extra)")
class TestMagneticDeclination:

    def test_declination_returns_float(self):
        dec = magnetic_declination(34.0, -118.0)
        assert isinstance(dec, float)
        # LA area declination should be roughly 10-13 degrees east
        assert 5.0 < dec < 20.0

    def test_true_to_magnetic(self):
        mag = true_to_magnetic(90.0, 12.0)
        assert mag == pytest.approx(78.0)

    def test_true_to_magnetic_wrap(self):
        mag = true_to_magnetic(5.0, 12.0)
        assert mag == pytest.approx(353.0)


# -------------------------------------------------------------------------
# Waypoint naming
# -------------------------------------------------------------------------

class TestGenerateWpNames:

    def test_count(self):
        names = generate_wp_names(5)
        assert len(names) == 5

    def test_format(self):
        names = generate_wp_names(3, prefix="B",
                                  date=datetime.date(2025, 3, 21))
        assert names[0] == "B2100"
        assert names[1] == "B2101"
        assert names[2] == "B2102"

    def test_five_chars(self):
        names = generate_wp_names(10, prefix="H",
                                  date=datetime.date(2025, 1, 5))
        for name in names:
            assert len(name) == 5


# -------------------------------------------------------------------------
# Flight plan fixture
# -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def flight_plan():
    """Create a sample flight plan for testing exports."""
    initialize_data(countries=["US"])
    b200 = KingAirB200()
    kedw = Airport("KEDW")
    wps = [
        Waypoint(34.7, -118.2, 0.0,
                 altitude_msl=ureg.Quantity(10000, "feet"), name="WP1"),
        Waypoint(34.9, -118.0, 45.0,
                 altitude_msl=ureg.Quantity(20000, "feet"), name="WP2"),
        Waypoint(35.1, -118.2, 180.0,
                 altitude_msl=ureg.Quantity(15000, "feet"), name="WP3"),
    ]
    plan = compute_flight_plan(b200, wps,
                               takeoff_airport=kedw, return_airport=kedw)
    return plan, b200


@pytest.fixture
def overnight_plan():
    """Single-segment plan whose cumulative time exceeds 24 hours."""
    import geopandas as gpd
    from shapely.geometry import LineString

    records = [{
        "geometry": LineString([(-118.0, 34.0), (-117.0, 34.0)]),
        "start_lat": 34.0,
        "start_lon": -118.0,
        "end_lat": 34.0,
        "end_lon": -117.0,
        "start_altitude": 10000.0,
        "end_altitude": 10000.0,
        "segment_type": "transit",
        "segment_name": "Overnight",
        "distance": 50.0,
        "time_to_segment": 25.5 * 60.0,
        "start_heading": 90.0,
        "end_heading": 90.0,
    }]
    return gpd.GeoDataFrame(records, crs="EPSG:4326")


def _make_minimal_plan_gdf(tailwind_kts=None):
    """Three-segment plan mirroring compute_flight_plan output.

    When *tailwind_kts* is given, the middle flight_line segment carries
    the wind-aware ``tailwind_kts`` column (other segments get NaN, as
    in real wind-aware plans).
    """
    import geopandas as gpd
    from shapely.geometry import LineString

    records = [
        {
            "geometry": LineString([(-118.0, 34.0), (-117.5, 34.0)]),
            "start_lat": 34.0, "start_lon": -118.0,
            "end_lat": 34.0, "end_lon": -117.5,
            "start_altitude": 0.0, "end_altitude": 15000.0,
            "segment_type": "takeoff", "segment_name": "Departure",
            "distance": 25.0, "time_to_segment": 12.0,
            "start_heading": 90.0, "end_heading": 90.0,
        },
        {
            "geometry": LineString([(-117.5, 34.0), (-117.0, 34.0)]),
            "start_lat": 34.0, "start_lon": -117.5,
            "end_lat": 34.0, "end_lon": -117.0,
            "start_altitude": 15000.0, "end_altitude": 15000.0,
            "segment_type": "flight_line", "segment_name": "FL-1",
            "distance": 25.0, "time_to_segment": 10.0,
            "start_heading": 90.0, "end_heading": 90.0,
        },
        {
            "geometry": LineString([(-117.0, 34.0), (-116.5, 34.0)]),
            "start_lat": 34.0, "start_lon": -117.0,
            "end_lat": 34.0, "end_lon": -116.5,
            "start_altitude": 15000.0, "end_altitude": 0.0,
            "segment_type": "approach", "segment_name": "Return",
            "distance": 25.0, "time_to_segment": 12.0,
            "start_heading": 90.0, "end_heading": 90.0,
        },
    ]
    if tailwind_kts is not None:
        records[1]["tailwind_kts"] = tailwind_kts
    return gpd.GeoDataFrame(records, crs="EPSG:4326")


# -------------------------------------------------------------------------
# Extract waypoints
# -------------------------------------------------------------------------

class TestExtractWaypoints:

    def test_count(self, flight_plan):
        plan, _ = flight_plan
        wps = extract_waypoints(plan)
        # n segments + 1 (final endpoint)
        assert len(wps) == len(plan) + 1

    def test_columns(self, flight_plan):
        plan, _ = flight_plan
        wps = extract_waypoints(plan)
        for col in ["wp", "lat", "lon", "alt_m", "alt_kft", "heading",
                     "speed_mps", "speed_kt", "dist_km", "dist_nm",
                     "cum_dist_km", "cum_dist_nm", "leg_time_min",
                     "cum_time_min", "segment_type", "segment_name"]:
            assert col in wps.columns

    def test_cumulative_distance_increases(self, flight_plan):
        plan, _ = flight_plan
        wps = extract_waypoints(plan)
        cum = wps["cum_dist_nm"].values
        assert all(cum[i] <= cum[i + 1] for i in range(len(cum) - 1))

    def test_sequential_wp_numbers(self, flight_plan):
        plan, _ = flight_plan
        wps = extract_waypoints(plan)
        assert wps["wp"].tolist() == list(range(len(plan) + 1))

    def test_non_contiguous_index_yields_sequential_wp(self):
        """Filtered/concatenated plans (index [0, 2, 5]) must still number
        waypoints 0..n with no gaps or collisions."""
        plan = _make_minimal_plan_gdf()
        plan.index = [0, 2, 5]
        wps = extract_waypoints(plan)
        assert wps["wp"].tolist() == list(range(len(plan) + 1))

    def test_headwind_from_wind_aware_plan(self):
        """tailwind_kts on a segment becomes a sign-flipped headwind_kt."""
        plan = _make_minimal_plan_gdf(tailwind_kts=-12.0)
        wps = extract_waypoints(plan)
        # Middle (flight_line) segment: 12 kt headwind; others 0.
        assert wps["headwind_kt"].tolist() == [0.0, 12.0, 0.0, 0.0]

    def test_headwind_zero_without_wind_columns(self):
        plan = _make_minimal_plan_gdf()
        wps = extract_waypoints(plan)
        assert (wps["headwind_kt"] == 0.0).all()


# -------------------------------------------------------------------------
# File export tests
# -------------------------------------------------------------------------

class TestExportFiles:

    TAKEOFF = datetime.datetime(2025, 6, 15, 15, 0, 0)

    def test_to_excel(self, flight_plan, tmp_path):
        plan, b200 = flight_plan
        path = str(tmp_path / "test.xlsx")
        to_excel(plan, path, aircraft=b200, takeoff_time=self.TAKEOFF,
                 mission_name="TEST")
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0

    def test_to_pilot_excel(self, flight_plan, tmp_path):
        plan, b200 = flight_plan
        path = str(tmp_path / "test_for_pilots.xlsx")
        to_pilot_excel(plan, path, aircraft=b200, takeoff_time=self.TAKEOFF,
                       mission_name="TEST")
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0

    def test_to_pilot_excel_coord_formats(self, flight_plan, tmp_path):
        plan, _ = flight_plan
        for fmt in ["DD MM", "DD MM SS", "NDDD MM.SS"]:
            path = str(tmp_path / f"pilot_{fmt.replace(' ', '_')}.xlsx")
            to_pilot_excel(plan, path, coord_format=fmt)
            assert os.path.exists(path)

    def test_to_foreflight_csv(self, flight_plan, tmp_path):
        plan, _ = flight_plan
        path = str(tmp_path / "test_FOREFLIGHT.csv")
        to_foreflight_csv(plan, path, takeoff_time=self.TAKEOFF)
        assert os.path.exists(path)

        with open(path) as f:
            lines = f.readlines()
        assert lines[0].strip() == "Waypoint,Description,LAT,LONG"
        assert len(lines) > 1

        # Companion file is written by default
        assert os.path.exists(str(tmp_path / "test_FOREFLIGHT_oneline.txt"))

    def test_to_foreflight_csv_no_oneline(self, flight_plan, tmp_path):
        plan, _ = flight_plan
        path = str(tmp_path / "no_oneline.csv")
        to_foreflight_csv(plan, path, write_oneline=False)
        assert os.path.exists(path)
        assert not os.path.exists(str(tmp_path / "no_oneline_oneline.txt"))

    def test_to_foreflight_csv_dot_csv_in_directory_name(self, flight_plan, tmp_path):
        plan, _ = flight_plan
        subdir = tmp_path / "plans.csv"
        subdir.mkdir()
        path = str(subdir / "ff.csv")
        to_foreflight_csv(plan, path, takeoff_time=self.TAKEOFF)
        assert os.path.exists(path)
        assert os.path.exists(str(subdir / "ff_oneline.txt"))

    def test_to_foreflight_csv_non_csv_suffix(self, flight_plan, tmp_path):
        plan, _ = flight_plan
        path = str(tmp_path / "ff_export.txt")
        to_foreflight_csv(plan, path, takeoff_time=self.TAKEOFF)
        assert os.path.exists(path)
        assert os.path.exists(str(tmp_path / "ff_export_oneline.txt"))

    def test_to_honeywell_fms(self, flight_plan, tmp_path):
        plan, _ = flight_plan
        path = str(tmp_path / "test_Honeywell.csv")
        to_honeywell_fms(plan, path, takeoff_time=self.TAKEOFF)
        assert os.path.exists(path)

        with open(path) as f:
            lines = f.readlines()
        assert lines[0].strip() == "E,WPT,FIX,LAT,LON"
        # All data lines start with 'x,'
        for line in lines[1:]:
            if line.strip():
                assert line.startswith("x,")

    def test_to_er2_csv(self, flight_plan, tmp_path):
        plan, _ = flight_plan
        path = str(tmp_path / "test_ER2.csv")
        to_er2_csv(plan, path, takeoff_time=self.TAKEOFF)
        assert os.path.exists(path)

        with open(path) as f:
            lines = f.readlines()
        assert "ID,Description,LAT,LONG" in lines[0]

    def test_to_icartt(self, flight_plan, tmp_path):
        plan, b200 = flight_plan
        path = str(tmp_path / "test.ict")
        to_icartt(plan, path, pi_name="Test PI", mission_name="TEST",
                  flight_date=self.TAKEOFF.date(), aircraft=b200,
                  takeoff_time=self.TAKEOFF)
        assert os.path.exists(path)

        with open(path) as f:
            content = f.read()
        # Check ICARTT v1001 header
        assert "1001" in content.split("\n")[0]
        # Check data variables are present
        assert "Latitude" in content
        assert "Longitude" in content
        assert "Altitude" in content

    def test_to_icartt_default_flight_date_from_takeoff(self, flight_plan, tmp_path):
        """Without flight_date, the header date is the takeoff date, not today."""
        plan, b200 = flight_plan
        path = str(tmp_path / "takeoff_date.ict")
        to_icartt(plan, path, pi_name="Test PI", mission_name="TEST",
                  aircraft=b200, takeoff_time=self.TAKEOFF)

        with open(path) as f:
            lines = f.readlines()

        today = datetime.date.today()
        takeoff_date = self.TAKEOFF.date()
        assert lines[6].strip() == (
            f"{takeoff_date.year}, {takeoff_date.month}, {takeoff_date.day}, "
            f"{today.year}, {today.month}, {today.day}"
        )

    def test_to_kml(self, flight_plan, tmp_path):
        plan, _ = flight_plan
        path = str(tmp_path / "test.kml")
        to_kml(plan, path, takeoff_time=self.TAKEOFF)
        assert os.path.exists(path)

        # No KMZ companion unless requested
        kmz_path = str(tmp_path / "test.kmz")
        assert not os.path.exists(kmz_path)

    def test_to_kml_with_kmz_companion(self, flight_plan, tmp_path):
        plan, _ = flight_plan
        path = str(tmp_path / "companion.kml")
        to_kml(plan, path, takeoff_time=self.TAKEOFF, write_kmz=True)
        assert os.path.exists(path)
        assert os.path.exists(str(tmp_path / "companion.kmz"))

    def test_to_kml_altitude_exaggeration(self, flight_plan, tmp_path):
        plan, _ = flight_plan
        path = str(tmp_path / "test_exag.kml")
        to_kml(plan, path, altitude_exaggeration=10.0)
        assert os.path.exists(path)

    def test_to_kmz_direct(self, flight_plan, tmp_path):
        plan, _ = flight_plan
        path = str(tmp_path / "test.kmz")
        to_kml(plan, path)
        assert os.path.exists(path)

    def test_to_gpx(self, flight_plan, tmp_path):
        plan, _ = flight_plan
        path = str(tmp_path / "test.gpx")
        to_gpx(plan, path, mission_name="TEST", takeoff_time=self.TAKEOFF)
        assert os.path.exists(path)

        with open(path) as f:
            content = f.read()
        assert "<gpx" in content
        assert "<rte>" in content

    def test_to_txt(self, flight_plan, tmp_path):
        plan, _ = flight_plan
        path = str(tmp_path / "test.txt")
        to_txt(plan, path, takeoff_time=self.TAKEOFF)
        assert os.path.exists(path)

        with open(path) as f:
            lines = f.readlines()
        # First line is header starting with #
        assert lines[0].startswith("#WP")
        # Data lines follow
        assert len(lines) > 1

    def test_no_takeoff_time(self, flight_plan, tmp_path):
        """All exports should work without a takeoff time."""
        plan, _ = flight_plan
        to_foreflight_csv(plan, str(tmp_path / "ff.csv"))
        to_honeywell_fms(plan, str(tmp_path / "hw.csv"))
        to_er2_csv(plan, str(tmp_path / "er2.csv"))
        to_txt(plan, str(tmp_path / "out.txt"))
        to_gpx(plan, str(tmp_path / "out.gpx"))
        to_kml(plan, str(tmp_path / "out.kml"))
        to_excel(plan, str(tmp_path / "out.xlsx"))
        to_pilot_excel(plan, str(tmp_path / "pilot.xlsx"))
        to_icartt(plan, str(tmp_path / "out.ict"))
        # All should exist
        for name in ["ff.csv", "hw.csv", "er2.csv", "out.txt", "out.gpx",
                      "out.kml", "out.xlsx", "pilot.xlsx", "out.ict"]:
            assert os.path.exists(str(tmp_path / name))


# -------------------------------------------------------------------------
# Content-validation tests
# -------------------------------------------------------------------------

class TestExportContentValidation:
    """Validate that exported files contain correct data, not just that
    they exist."""

    TAKEOFF = datetime.datetime(2025, 6, 15, 15, 0, 0)

    def test_foreflight_csv_coordinates(self, flight_plan, tmp_path):
        """Verify CSV data rows contain coordinate values matching waypoints."""
        plan, _ = flight_plan
        path = str(tmp_path / "ff_content.csv")
        to_foreflight_csv(plan, path, takeoff_time=self.TAKEOFF)

        wps = extract_waypoints(plan)

        with open(path) as f:
            lines = f.readlines()

        # Header + at least as many data lines as waypoints
        assert len(lines) >= len(wps) + 1

        # Parse each data row and compare lat/lon to extracted waypoints
        for i, line in enumerate(lines[1:]):
            if not line.strip():
                continue
            parts = line.strip().split(",")
            csv_lat = float(parts[2])
            csv_lon = float(parts[3])
            # Match against the corresponding waypoint
            assert csv_lat == pytest.approx(wps.iloc[i]["lat"], abs=1e-6)
            assert csv_lon == pytest.approx(wps.iloc[i]["lon"], abs=1e-6)

    def test_foreflight_csv_altitude_in_description(self, flight_plan, tmp_path):
        """Verify the description field includes altitude info."""
        plan, _ = flight_plan
        path = str(tmp_path / "ff_alt.csv")
        to_foreflight_csv(plan, path, takeoff_time=self.TAKEOFF)

        with open(path) as f:
            lines = f.readlines()

        # Every data line description should contain 'ALT='
        for line in lines[1:]:
            if line.strip():
                assert "ALT=" in line

    def test_gpx_waypoint_count_and_altitudes(self, flight_plan, tmp_path):
        """Parse GPX with gpxpy, verify waypoint count and altitude values."""
        import gpxpy

        plan, _ = flight_plan
        path = str(tmp_path / "content.gpx")
        to_gpx(plan, path, mission_name="TEST", takeoff_time=self.TAKEOFF)

        wps = extract_waypoints(plan)

        with open(path) as f:
            gpx = gpxpy.parse(f)

        assert len(gpx.routes) == 1
        route = gpx.routes[0]
        assert len(route.points) == len(wps)

        for i, rpt in enumerate(route.points):
            expected_alt = wps.iloc[i]["alt_m"] or 0
            assert rpt.latitude == pytest.approx(wps.iloc[i]["lat"], abs=1e-6)
            assert rpt.longitude == pytest.approx(wps.iloc[i]["lon"], abs=1e-6)
            assert rpt.elevation == pytest.approx(expected_alt, abs=1e-1)

    def test_gpx_round_trip(self, flight_plan, tmp_path):
        """Export GPX, reimport with gpxpy, compare lat/lon/alt."""
        import gpxpy

        plan, _ = flight_plan
        path = str(tmp_path / "roundtrip.gpx")
        to_gpx(plan, path, mission_name="ROUNDTRIP", takeoff_time=self.TAKEOFF)

        wps = extract_waypoints(plan)

        with open(path) as f:
            gpx = gpxpy.parse(f)

        route = gpx.routes[0]
        for i, rpt in enumerate(route.points):
            wp = wps.iloc[i]
            assert rpt.latitude == pytest.approx(wp["lat"], abs=1e-6)
            assert rpt.longitude == pytest.approx(wp["lon"], abs=1e-6)
            expected_alt = wp["alt_m"] or 0
            assert rpt.elevation == pytest.approx(expected_alt, abs=0.5)

    def test_kml_placemarks(self, flight_plan, tmp_path):
        """Verify KML output contains Placemark elements for each waypoint."""
        plan, _ = flight_plan
        path = str(tmp_path / "content.kml")
        to_kml(plan, path, takeoff_time=self.TAKEOFF)

        wps = extract_waypoints(plan)

        with open(path) as f:
            content = f.read()

        # Each waypoint should have a Placemark
        placemark_count = content.count("<Placemark")
        # One placemark per waypoint + one for the flight path LineString
        assert placemark_count == len(wps) + 1

        # Verify the KML is valid XML
        import xml.etree.ElementTree as ET
        tree = ET.parse(path)
        root = tree.getroot()
        # Namespace-agnostic check for Placemark elements
        ns = {"kml": "http://www.opengis.net/kml/2.2"}
        placemarks = root.findall(".//kml:Placemark", ns)
        assert len(placemarks) == len(wps) + 1

    def test_icartt_header_format_and_data_rows(self, flight_plan, tmp_path):
        """Verify ICARTT header format and data row count."""
        plan, b200 = flight_plan
        path = str(tmp_path / "content.ict")
        to_icartt(plan, path, pi_name="Test PI", mission_name="TEST",
                  flight_date=self.TAKEOFF.date(), aircraft=b200,
                  takeoff_time=self.TAKEOFF, interval_seconds=60.0)

        with open(path) as f:
            all_lines = f.readlines()

        # First line: n_header, 1001
        first_parts = all_lines[0].strip().split(",")
        n_header = int(first_parts[0].strip())
        assert first_parts[1].strip() == "1001"

        # The declared header count should match actual header lines
        assert len(all_lines) > n_header

        # Data rows start after header
        data_lines = [line for line in all_lines[n_header:] if line.strip()]
        assert len(data_lines) > 0

        # Each data row should have 7 comma-separated values
        # (Start_UTC, Lat, Lon, Alt, speed, Bearing, SZA)
        for line in data_lines:
            values = line.strip().split(",")
            assert len(values) == 7

        # Verify column header is last header line
        col_header = all_lines[n_header - 1].strip()
        assert "Start_UTC" in col_header
        assert "Latitude" in col_header
        assert "Longitude" in col_header

    def test_icartt_data_values_in_range(self, flight_plan, tmp_path):
        """Verify ICARTT data values are within reasonable ranges."""
        plan, b200 = flight_plan
        path = str(tmp_path / "range.ict")
        to_icartt(plan, path, pi_name="Test PI", mission_name="TEST",
                  flight_date=self.TAKEOFF.date(), aircraft=b200,
                  takeoff_time=self.TAKEOFF)

        with open(path) as f:
            all_lines = f.readlines()

        n_header = int(all_lines[0].strip().split(",")[0].strip())
        data_lines = [line for line in all_lines[n_header:] if line.strip()]

        for line in data_lines:
            vals = [float(v.strip()) for v in line.strip().split(",")]
            utc_s, lat, lon, alt, spd, hdg, sza = vals
            assert 0 <= utc_s <= 86400, f"UTC seconds out of range: {utc_s}"
            assert -90 <= lat <= 90, f"Latitude out of range: {lat}"
            assert -180 <= lon <= 180, f"Longitude out of range: {lon}"
            assert alt >= 0, f"Altitude negative: {alt}"
            assert 0 <= hdg <= 360 or hdg == -9999, f"Heading out of range: {hdg}"

    def test_honeywell_fms_waypoint_count(self, flight_plan, tmp_path):
        """Verify Honeywell FMS data row count matches waypoint count."""
        plan, _ = flight_plan
        path = str(tmp_path / "hw_content.csv")
        to_honeywell_fms(plan, path, takeoff_time=self.TAKEOFF)

        wps = extract_waypoints(plan)

        with open(path) as f:
            lines = f.readlines()

        # Header + data lines
        data_lines = [line for line in lines[1:] if line.strip()]
        assert len(data_lines) == len(wps)

        # Each data line should have the waypoint coordinates in NDDMM format
        for line in data_lines:
            parts = line.strip().split(",")
            assert len(parts) == 5
            assert parts[0] == "x"
            # LAT should start with N or S
            lat_field = parts[3].strip()
            assert lat_field[0] in ("N", "S")
            # LON should start with E or W
            lon_field = parts[4].strip()
            assert lon_field[0] in ("E", "W")

    def test_er2_csv_utc_wraps_past_midnight(self, overnight_plan, tmp_path):
        """A cumulative time of 25.5 h labels the final waypoint 1:30."""
        path = str(tmp_path / "er2_wrap.csv")
        to_er2_csv(overnight_plan, path)

        with open(path) as f:
            data_lines = [line for line in f.readlines()[1:] if line.strip()]

        last_utc = data_lines[-1].split(",")[5].strip()
        assert last_utc == "1:30"

    def test_kml_utc_wraps_past_midnight(self, overnight_plan, tmp_path):
        """A cumulative time of 25.5 h labels the final waypoint 01:30."""
        path = str(tmp_path / "kml_wrap.kml")
        to_kml(overnight_plan, path)

        with open(path) as f:
            content = f.read()

        assert "UTC: 01:30" in content
        assert "UTC: 25:" not in content

    def test_excel_headwind_columns_from_wind_aware_plan(self, tmp_path):
        """to_excel writes HdWind [kt]/[m/s] from the plan's tailwind_kts."""
        openpyxl = pytest.importorskip("openpyxl")

        plan = _make_minimal_plan_gdf(tailwind_kts=-12.0)
        path = str(tmp_path / "wind.xlsx")
        to_excel(plan, path, takeoff_time=self.TAKEOFF)

        ws = openpyxl.load_workbook(path).active
        headers = [c.value for c in ws[1]]
        kt_col = headers.index("HdWind [kt]") + 1
        mps_col = headers.index("HdWind [m/s]") + 1

        # As in MovingLines, a leg's wind is on the row where it ends: row 4
        # for the flight line (rows: header, start, end of takeoff, ...).
        assert ws.cell(row=4, column=kt_col).value == pytest.approx(12.0)
        assert ws.cell(row=4, column=mps_col).value == pytest.approx(
            (12.0 * ureg.knot).m_as("meter/second")
        )
        # Still-air segments stay 0
        assert ws.cell(row=2, column=kt_col).value == pytest.approx(0.0)
        assert ws.cell(row=3, column=mps_col).value == pytest.approx(0.0)


# -------------------------------------------------------------------------
# TrackAir export tests
# -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def flight_plan_with_lines():
    """Flight plan containing FlightLine segments for TrackAir testing."""
    initialize_data(countries=["US"])
    b200 = KingAirB200()
    kedw = Airport("KEDW")
    fl1 = FlightLine.start_length_azimuth(
        lat1=34.5, lon1=-118.0,
        length=ureg.Quantity(20000, "meter"),
        az=90.0,
        altitude_msl=ureg.Quantity(15000, "feet"),
        site_name="Line1",
    )
    fl2 = FlightLine.start_length_azimuth(
        lat1=34.6, lon1=-118.0,
        length=ureg.Quantity(20000, "meter"),
        az=90.0,
        altitude_msl=ureg.Quantity(15000, "feet"),
        site_name="Line2",
    )
    plan = compute_flight_plan(b200, [fl1, fl2],
                               takeoff_airport=kedw, return_airport=kedw)
    return plan, b200


class TestToTrackAir:

    def test_creates_file(self, flight_plan_with_lines, tmp_path):
        plan, _ = flight_plan_with_lines
        path = str(tmp_path / "plan.txt")
        to_trackair(plan, path)
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0

    def test_required_sections(self, flight_plan_with_lines, tmp_path):
        plan, _ = flight_plan_with_lines
        path = str(tmp_path / "sections.txt")
        to_trackair(plan, path, mission_name="TEST", author="R. Pavlick")
        text = Path(path).read_text()
        assert "[general]" in text
        assert "[spex]" in text
        assert "[strips]" in text

    def test_mission_and_author(self, flight_plan_with_lines, tmp_path):
        plan, _ = flight_plan_with_lines
        path = str(tmp_path / "meta.txt")
        to_trackair(plan, path, mission_name="SCOAPE2", author="A. Chlus")
        text = Path(path).read_text()
        assert "Flight plan name = SCOAPE2" in text
        assert "Designed by = A. Chlus" in text

    def test_strips_count(self, flight_plan_with_lines, tmp_path):
        plan, _ = flight_plan_with_lines
        path = str(tmp_path / "strips.txt")
        to_trackair(plan, path)
        n_lines = plan[plan["segment_type"] == "flight_line"].shape[0]
        text = Path(path).read_text()
        for i in range(1, n_lines + 1):
            assert f"\n{i}=" in text

    def test_strips_format(self, flight_plan_with_lines, tmp_path):
        """Each strip line should be N=lat,lon,lat,lon with four decimal values."""
        plan, _ = flight_plan_with_lines
        path = str(tmp_path / "fmt.txt")
        to_trackair(plan, path)
        text = Path(path).read_text()
        in_strips = False
        for line in text.splitlines():
            if line.strip() == "[strips]":
                in_strips = True
                continue
            if in_strips and "=" in line:
                _, coords = line.split("=", 1)
                parts = coords.split(",")
                assert len(parts) == 4
                for part in parts:
                    float(part)  # should not raise

    def test_with_sensor(self, flight_plan_with_lines, tmp_path):
        plan, _ = flight_plan_with_lines
        path = str(tmp_path / "sensor.txt")
        to_trackair(plan, path, sensor=AVIRIS3())
        text = Path(path).read_text()
        # FOV and swath width should be non-empty numbers
        for line in text.splitlines():
            if line.startswith("Field of view ="):
                assert line.split("=", 1)[1].strip() != ""
            if line.startswith("Swath width (meters) ="):
                assert line.split("=", 1)[1].strip() != ""

    def test_without_sensor_leaves_fields_empty(self, flight_plan_with_lines, tmp_path):
        plan, _ = flight_plan_with_lines
        path = str(tmp_path / "nosensor.txt")
        to_trackair(plan, path)
        text = Path(path).read_text()
        for line in text.splitlines():
            if line.startswith("Field of view ="):
                assert line.split("=", 1)[1].strip() == ""
            if line.startswith("Swath width (meters) ="):
                assert line.split("=", 1)[1].strip() == ""


@pytest.mark.parametrize("writer, name", [
    (to_txt, "a.txt"), (to_er2_csv, "a.csv"), (to_foreflight_csv, "a.csv"),
    (to_honeywell_fms, "a.csv"), (to_kml, "a.kml"), (to_icartt, "a.ict"),
])
def test_takeoff_time_is_converted_to_utc(flight_plan, tmp_path, writer, name):
    """The same moment gives the same file in any time zone."""
    utc = datetime.datetime(2027, 6, 16, 1, 30, tzinfo=datetime.timezone.utc)
    pacific = utc.astimezone(datetime.timezone(datetime.timedelta(hours=-7)))
    texts = []
    for i, time in enumerate((utc.replace(tzinfo=None), pacific)):
        (tmp_path / str(i)).mkdir()
        path = tmp_path / str(i) / name
        writer(flight_plan[0], str(path), takeoff_time=time)
        texts.append(re.sub(r'(id="|#)\d+', "", path.read_text()))  # KML numbers its parts
    assert texts[0] == texts[1]
