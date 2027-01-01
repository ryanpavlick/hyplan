"""Tests for multi-aircraft missions and briefings."""

import datetime

import matplotlib.pyplot as plt
import numpy as np
import pytest
from pyproj import Geod
from shapely.affinity import translate
from shapely.geometry import MultiPolygon, Polygon, box

from hyplan.aircraft import NASA_ER2, NASA_P3, BAS_TwinOtter
from hyplan.exceptions import HyPlanValueError
from hyplan.exports import generate_wp_names, to_docx, to_pptx
from hyplan.exports.briefing import _coverage
from hyplan.flight_line import FlightLine
from hyplan.instruments import AVIRIS3
from hyplan.mission import Mission
from hyplan.moving_lines import MovingLinesAnnotation, read_moving_lines_annotations
from hyplan.planning import PlanIssue, compute_flight_plan
from hyplan.plotting import plot_mission_altitude, plot_mission_map, plot_mission_sun
from hyplan.swath import generate_swath_polygon
from hyplan.units import ureg
from hyplan.waypoint import Waypoint
from hyplan.winds import ConstantWindField

UTC = datetime.timezone.utc
T0 = datetime.datetime(2027, 6, 15, 18, 0, tzinfo=UTC)
GEOD = Geod(ellps="WGS84")
MIN, NMI, FT = ureg.minute, ureg.nautical_mile, ureg.feet


@pytest.fixture(scope="module")
def p3():
    return NASA_P3()


def leg(lat, lon_from, lon_to, altitude=18_000, **kwargs):
    heading = 90.0 if lon_to > lon_from else 270.0
    return [
        Waypoint(lat, lon_from, heading, altitude * FT, name="a"),
        Waypoint(lat, lon_to, heading, altitude * FT, name="b", **kwargs)]


def minutes(a, b):
    return (a - b).total_seconds() / 60


class TestPositions:
    def test_follows_the_great_circle(self, p3):
        mission = Mission()
        flight = mission.add("x", p3, leg(50.0, -130.0, -110.0), T0.replace(tzinfo=None))
        assert flight.takeoff_time == T0
        half = mission.position_at(T0 + (flight.landing_time - T0) / 2)["x"]
        lon, lat = GEOD.npts(-130.0, 50.0, -110.0, 50.0, 1)[0]
        assert GEOD.inv(half.longitude, half.latitude, lon, lat)[2] < 2000
        assert half.latitude > 50.3
        assert half.altitude_msl.m_as(FT) == pytest.approx(18_000)

    def test_only_while_airborne(self, p3):
        mission = Mission()
        flight = mission.add("x", p3, leg(36.0, -120.0, -119.0), T0)
        assert mission.position_at(T0 - datetime.timedelta(seconds=1)) == {}
        assert mission.position_at(flight.landing_time + datetime.timedelta(seconds=1)) == {}
        assert mission.position_at(T0)["x"].longitude == pytest.approx(-120.0)

    def test_hold_and_dateline(self, p3):
        mission = Mission()
        points = [*leg(20.0, 179.0, -179.0, delay=10 * MIN),
                  Waypoint(20.0, -178.0, 90.0, 18_000 * FT)]
        mission.add("x", p3, points, T0)
        track = mission.track("x", 0.5 * MIN)
        assert track["longitude"].between(-180, 180).all()
        assert (track["longitude"].abs() > 177.9).all()
        # Holds are flown as orbits beside the point.
        loiter = mission["x"].plan["time_to_segment"].iloc[0]
        during = track["time"].between(
            T0 + datetime.timedelta(minutes=loiter), T0 + datetime.timedelta(minutes=loiter + 10))
        assert during.sum() == 20
        assert (track.loc[during, "longitude"] + 179.0).abs().max() < 0.1

    def test_altitude_changes_evenly(self, p3):
        plan = compute_flight_plan(p3, leg(36.0, -120.0, -117.0))
        plan.loc[0, "start_altitude"] = 8_000
        mission = Mission()
        flight = mission.add_plan("x", plan, T0)
        half = mission.position_at(T0 + (flight.landing_time - T0) / 2)["x"]
        assert half.altitude_msl.m_as(FT) == pytest.approx(13_000, abs=20)


    def test_still_there_at_landing_time(self, p3):
        for i in range(12):
            mission = Mission()
            flight = mission.add("x", p3, leg(36.0, -120.0, -119.0 + 0.013 * i), T0)
            assert "x" in mission.position_at(flight.landing_time)

    def test_hold_is_flown_at_full_speed(self, p3):
        mission = Mission()
        flight = mission.add("x", p3, [Waypoint(36.0, -119.0, 90.0, 18_000 * FT, delay=30 * MIN),
                                       Waypoint(36.0, -118.0, 90.0, 18_000 * FT)], T0)
        hold = flight.plan.iloc[0]
        track = mission.track("x", 5 * ureg.second).iloc[:300]
        lon, lat = track["longitude"].to_numpy(), track["latitude"].to_numpy()
        flown = GEOD.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])[2].sum() / 1852
        planned = hold["distance"] / hold["time_to_segment"] * 299 / 12
        assert flown == pytest.approx(planned, rel=0.07)

    def test_hold_without_a_distance(self, p3):
        """Pauses in a climb have none, so they go on at the speed before them."""
        points = [*leg(36.0, -120.0, -119.0, delay=30 * MIN), Waypoint(36.0, -118.0, 90.0, 18_000 * FT)]
        plan = compute_flight_plan(p3, points)
        whole = len(Mission().add_plan("x", plan, T0)._knots)
        plan.loc[plan["segment_type"] == "loiter", "distance"] = 0.0
        assert len(Mission().add_plan("x", plan, T0)._knots) == whole > 400

    @pytest.mark.parametrize("missing", [float("nan"), None])
    def test_missing_altitude(self, p3, missing):
        plan = compute_flight_plan(p3, leg(36.0, -120.0, -117.0))
        plan["start_altitude"] = plan["start_altitude"].astype(object)
        plan.loc[0, "start_altitude"] = missing
        with pytest.raises(HyPlanValueError, match="no start_altitude in row 1"):
            Mission().add_plan("x", plan, T0)


class TestSeparation:
    def head_on(self, p3, height=18_500):
        mission = Mission()
        mission.add("east", p3, leg(36.0, -120.0, -118.0), T0)
        mission.add("west", p3, leg(36.0, -118.0, -120.0, height), T0)
        return mission

    def test_head_on(self, p3):
        close, = self.head_on(p3).close_approaches()
        assert close.flights == ("east", "west")
        assert close.horizontal.m_as(NMI) < 0.5
        assert close.vertical.m_as(FT) == pytest.approx(500)
        assert close.longitude == pytest.approx(-119.0, abs=0.02)
        assert close.start < close.time < close.end
        assert 0.5 < minutes(close.end, close.start) < 1.5

    def test_distance_between_samples(self):
        er2 = NASA_ER2()
        for late in np.arange(0.0, 5.0, 0.5):
            mission = Mission()
            mission.add("east", er2, leg(36.0, -120.0, -118.0, 60_000), T0)
            mission.add("west", er2, leg(36.0, -118.0, -120.0, 60_000),
                        T0 + datetime.timedelta(seconds=late))
            for limit in (5.0, 0.25):
                close, = mission.close_approaches(horizontal=limit * NMI)
                assert close.horizontal.m_as(NMI) < 0.02

    @pytest.mark.parametrize("late", [7, 11, 15, 19])
    @pytest.mark.parametrize("hold_first", [True, False])
    def test_anywhere_on_a_hold(self, p3, late, hold_first):
        flights = [
            ("hold", [Waypoint(36.0, -119.0, 90.0, 18_000 * FT, delay=30 * MIN),
                      Waypoint(37.0, -119.0, 0.0, 18_000 * FT)], T0),
            ("through", leg(36.0, -119.6, -117.0), T0 + datetime.timedelta(minutes=late))]
        mission = Mission()
        for flight in flights if hold_first else flights[::-1]:
            mission.add(flight[0], p3, *flight[1:])
        close = mission.close_approaches()[0]
        assert close.horizontal.m_as(NMI) < 0.3
        # The place given is the first flight's, on its orbit or its track.
        assert GEOD.inv(close.longitude, close.latitude, -119.0, 36.0)[2] / 1852 < 8

    def test_two_holds(self, p3):
        mission = Mission()
        for name, lat in (("a", 36.0), ("b", 36.05)):
            mission.add(name, p3, [Waypoint(lat, -119.0, 90.0, 18_000 * FT, delay=30 * MIN),
                                   Waypoint(lat, -118.0, 90.0, 18_000 * FT)], T0)
        assert mission.close_approaches()[0].horizontal.m_as(NMI) < 0.3

    def test_vertical_limit(self, p3):
        mission = self.head_on(p3, 20_000)
        assert mission.close_approaches() == []
        assert len(mission.close_approaches(vertical=3_000 * FT)) == 1

    def test_not_airborne_together(self, p3):
        mission = self.head_on(p3)
        mission.set_takeoff("west", T0 + datetime.timedelta(hours=5))
        assert mission.close_approaches() == []
        assert len(mission.separation("east", "west")) == 0

    def test_table(self, p3):
        table = self.head_on(p3).separation("east", "west")
        assert table["horizontal_nmi"].iloc[0] == pytest.approx(97, abs=1)
        assert table["horizontal_nmi"].min() < 6
        assert (table["vertical_ft"] - 500).abs().max() < 1e-6


class TestTiming:
    def test_meet(self, p3):
        mission = Mission()
        mission.add("lead", NASA_ER2(), leg(36.0, -121.0, -118.0, 60_000), T0)
        mission.add("trail", p3, leg(36.0, -122.0, -118.0), T0)
        new = mission.meet("trail", "lead", at=(36.0, -119.0), lag=2 * MIN)
        assert mission["trail"].takeoff_time == new
        assert mission["lead"].takeoff_time == T0
        late = minutes(*(mission.time_at(n, (36.0, -119.0)) for n in ("trail", "lead")))
        assert late == pytest.approx(2, abs=0.02)

    def test_first_pass_is_used(self, p3):
        mission = Mission()
        mission.add("x", p3, [*leg(36.0, -120.0, -118.0), Waypoint(36.0, -120.0, 270.0, 18_000 * FT)], T0)
        assert minutes(mission.time_at("x", (36.0, -119.0)), T0) < 12

    def test_first_pass_when_turning_back_nearby(self):
        otter = BAS_TwinOtter()
        for turn in np.linspace(-119.0, -118.98, 20):
            mission = Mission()
            flight = mission.add("x", otter, [
                Waypoint(36.0, lon, heading, 8_000 * FT) for lon, heading in (
                    (-120.0, 90.0), (turn, 90.0), (turn, 270.0), (-120.0, 270.0))], T0)
            first_leg = flight.plan["time_to_segment"].iloc[0]
            assert minutes(mission.time_at("x", (36.0, -119.03)), T0) < first_leg

    def test_the_nearest_line_is_used(self, p3):
        """Not a neighbouring line that is also within the radius."""
        mission = Mission()
        mission.add("x", p3, [*leg(36.0, -120.0, -119.0), *leg(36.05, -119.0, -120.0)], T0)
        arrival = mission.time_at("x", (36.05, -119.1), within=15 * NMI)
        assert mission.position_at(arrival)["x"].latitude == pytest.approx(36.05, abs=0.005)

    def test_small_radius(self):
        mission = Mission()
        mission.add("x", NASA_ER2(), leg(36.0, -120.0, -118.0, 60_000), T0)
        for _, at in mission.track("x", 17.3 * ureg.second).iterrows():
            found = mission.time_at("x", (at["latitude"], at["longitude"]), within=0.1 * NMI)
            assert abs((found - at["time"]).total_seconds()) < 0.1
        with pytest.raises(HyPlanValueError, match=r"no nearer than 0\.3 nmi"):
            mission.time_at("x", (36.0 + 0.33 / 60, -119.99), within=0.1 * NMI)

    def test_best_try_is_kept(self, p3, caplog):
        class Flips(ConstantWindField):
            """A wind that reverses every 31 minutes."""

            def wind_at(self, lat, lon, altitude, time):
                u, v = super().wind_at(lat, lon, altitude, time)
                spell = (time.replace(tzinfo=None) - T0.replace(tzinfo=None)).total_seconds() // 1860
                return (u if spell % 2 else -u), v

        place, warned = (36.0, -119.0), 0
        for late in range(120, 200, 10):
            mission = Mission()
            mission.add("x", p3, leg(36.0, -126.0, -118.0), T0,
                        wind_source=Flips(40 * ureg.meter / ureg.second, 90.0))
            target = T0 + datetime.timedelta(minutes=late)
            caplog.clear()
            mission.arrive_at("x", place, target)
            off = (mission.time_at("x", place) - target).total_seconds()
            if caplog.records:
                warned += 1
                side = "late" if off > 0 else "early"
                assert f"will be {abs(off):.0f} s {side}" in caplog.text
            else:
                assert abs(off) < 1.0
        assert warned

    def test_never_passes(self, p3):
        mission = Mission()
        mission.add("x", p3, leg(36.0, -120.0, -118.0), T0)
        with pytest.raises(HyPlanValueError, match="never passes within 5 nmi"):
            mission.arrive_at("x", (37.0, -119.0), T0)
        assert mission["x"].takeoff_time == T0
        with pytest.raises(HyPlanValueError, match="itself"):
            mission.meet("x", "x", at=(36.0, -119.0))

    def test_replans_in_changing_wind(self, p3):
        class Rising(ConstantWindField):
            """A headwind that grows through the day."""

            def wind_at(self, lat, lon, altitude, time):
                hours = (time.replace(tzinfo=None) - T0.replace(tzinfo=None)).total_seconds() / 3600
                u, v = super().wind_at(lat, lon, altitude, time)
                return u * (1 + hours), v

        wind = Rising(20 * ureg.meter / ureg.second, 90.0)
        mission = Mission()
        mission.add("x", p3, leg(36.0, -122.0, -118.0), T0, wind_source=wind)
        before = mission["x"].duration
        target = T0 + datetime.timedelta(hours=3)
        mission.arrive_at("x", (36.0, -119.0), target)
        assert mission["x"].duration > before * 1.05
        assert minutes(mission.time_at("x", (36.0, -119.0)), target) == pytest.approx(0, abs=0.03)


def test_building_errors(p3):
    mission = Mission()
    mission.add("x", p3, leg(36.0, -120.0, -119.0), T0)
    with pytest.raises(HyPlanValueError, match="already has"):
        mission.add("x", p3, leg(36.0, -120.0, -119.0), T0)
    with pytest.raises(HyPlanValueError, match="No flight named 'y'; have x"):
        mission["y"]


@pytest.fixture(scope="module")
def joint(p3):
    def lines(altitude):
        return [
            FlightLine.start_length_azimuth(
                36.0 + 0.3 * i, -118.4 if i % 2 else -119.5, 100 * ureg.km,
                270.0 if i % 2 else 90.0, altitude_msl=altitude * FT, site_name=f"L{i}")
            for i in range(2)]

    mission = Mission("Joint survey")
    mission.add("High", NASA_ER2(), lines(60_000), T0)
    mission.add("Low", p3, lines(18_000), T0 + datetime.timedelta(minutes=5))
    return mission


def test_summary_and_checks(joint):
    table = joint.summary()
    assert list(table["flight"]) == ["High", "Low"]
    assert list(table["max_altitude_ft"]) == pytest.approx([60_000, 18_000])
    assert joint.check() == {"High": [], "Low": []}
    assert joint.check(max_endurance=0.1)["Low"][0].code == "endurance"


def test_moving_lines_workbook(tmp_path, joint, p3):
    pytest.importorskip("openpyxl")
    path = tmp_path / "m.xlsx"
    joint.to_excel(path)
    er2 = NASA_ER2()
    back = Mission.from_moving_lines(path, {"ER-2 High": er2, "P-3 Orion Low": p3})
    assert back.name == "Joint survey"
    assert [f.takeoff_time for f in back] == [f.takeoff_time for f in joint]
    with pytest.raises(HyPlanValueError, match="'P-3 Orion Low'"):
        Mission.from_moving_lines(path, {"ER-2 High": er2})


def test_marks_keep_their_flight(tmp_path, p3):
    pytest.importorskip("openpyxl")
    path = tmp_path / "m.xlsx"
    names = [
        "Short", "North/South leg", "Morning flight over the Sierra Nevada",
        "Morning flight over the Sierra foothills", "Snow survey number 1 of 9"]
    mission = Mission("Marks")
    for name in names:
        mission.add(name, p3, leg(36.0, -120.0, -119.0), T0)
    marks = [MovingLinesAnnotation(n, "drop_sonde", [(36.0, -119.5)], n) for n in [*names, "Other"]]
    mission.to_excel(path, annotations=marks)
    sheets = [f.name for f in Mission.from_moving_lines(path, p3)]
    assert sheets[1] == "P-3 Orion North-South leg"
    assert len(set(sheets)) == len(names)
    assert [m.flight for m in read_moving_lines_annotations(path)] == [*sheets, "Other"]


def test_plots(joint):
    for fig, ax in (
        plot_mission_altitude(joint), plot_mission_sun(joint),
        plot_mission_map(joint, basemap=False, study_area=box(-119, 36, -118.5, 36.2)),
    ):
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels[:2] == ["High", "Low"]
        plt.close(fig)


class TestBriefing:
    AREA = box(-119.5, 35.9, -118.4, 36.4)
    SWATHS = (box(-119.5, 35.9, -118.4, 36.15),)

    def slides(self, path):
        pptx = pytest.importorskip("pptx")
        out = []
        for slide in pptx.Presentation(path).slides:
            text = [s.text_frame.text for s in slide.shapes if s.has_text_frame]
            tables = [
                [[c.text for c in row.cells] for row in s.table.rows]
                for s in slide.shapes if s.has_table]
            out.append((text, tables))
        return out

    def test_slides(self, tmp_path, joint):
        pytest.importorskip("pptx")
        path = tmp_path / "b.pptx"
        to_pptx(joint, path, basemap=False, swaths=self.SWATHS, study_area=self.AREA)
        slides = self.slides(path)
        assert [text[0] for text, _ in slides] == [
            "Joint survey", "Summary", "Map", "Altitude", "Sun elevation",
            "Waypoints: High", "Waypoints: Low", "Coverage", "Checks"]
        assert slides[1][1][0][1][:3] == ["High", "ER-2", "18:00"]
        assert "50.1% of the study area" in slides[-2][0][1]
        assert "Not checked: terrain, airspace" in slides[-1][0][1]

    def test_long_tables_continue(self, tmp_path, p3):
        pytest.importorskip("pptx")
        points = [Waypoint(36.0, -120.0 + 0.5 * i, 90.0, 18_000 * FT) for i in range(20)]
        path = tmp_path / "b.pptx"
        to_pptx(compute_flight_plan(p3, points), path, p3, T0, "Solo", sections=["waypoints"])
        slides = self.slides(path)
        assert [text[0] for text, _ in slides[1:]] == [
            "Waypoints (1 of 2)", "Waypoints (2 of 2)"]
        assert sum(len(tables[0]) - 1 for _, tables in slides[1:]) == 20

    def test_problems_are_listed(self, tmp_path, joint):
        pytest.importorskip("pptx")
        path = tmp_path / "b.pptx"
        issues = {"High": [PlanIssue("terrain_clearance", "Too low over the ridge.")]}
        to_pptx(joint, path, sections=["checks"], issues=issues)
        text = self.slides(path)[1][0][1]
        assert "High: Too low over the ridge." in text
        assert "Low: not checked." in text

        assert any("Terrain is covered only if" in line for line in text.splitlines())

    def test_nearest_approaches_are_listed(self, tmp_path, p3):
        pytest.importorskip("pptx")
        mission = Mission()
        mission.add("a", p3, leg(36.0, -124.0, -112.0), T0)
        for i in range(10):  # each later crossing is nearer
            mission.add(f"b{i}", p3, leg(36.0 + 0.005 * (10 - i), -112.0, -124.0),
                        T0 + datetime.timedelta(minutes=8 * i))
        close = mission.close_approaches()
        near = sorted(c.horizontal.m_as(NMI) for c in close)
        path = tmp_path / "b.pptx"
        to_pptx(mission, path, sections=["checks"])
        text = self.slides(path)[1][0][1]
        assert text.count("come within") == 8
        assert f"come within {near[0]:.1f} nmi" in text
        assert f"{len(close) - 8} more close approaches" in text

    def test_several_days(self, tmp_path, p3):
        pytest.importorskip("pptx")
        mission = Mission("Two days")
        mission.add("Day 1", p3, leg(36.0, -120.0, -119.0), T0)
        mission.add("Day 2", p3, leg(36.0, -120.0, -119.0), T0 + datetime.timedelta(days=1))
        path = tmp_path / "b.pptx"
        to_pptx(mission, path, sections=["summary", "waypoints"])
        cover, summary, *waypoints = self.slides(path)
        assert cover[0][1].startswith("2027-06-15 18:00 to 2027-06-16 18:")
        assert [row[2] for row in summary[1][0][1:]] == ["06-15 18:00", "06-16 18:00"]
        assert [tables[0][1][8] for _, tables in waypoints] == ["06-15 18:00", "06-16 18:00"]

    def test_holds_are_counted_once(self, tmp_path, p3):
        pytest.importorskip("pptx")
        points = [Waypoint(36.0, -120.0 + i, 90.0, 18_000 * FT, delay=d) for i, d in enumerate(
            [7 * MIN, 20 * MIN, None])]
        plan = compute_flight_plan(p3, points)
        path = tmp_path / "b.pptx"
        to_pptx(plan, path, p3, T0, sections=["waypoints"])
        rows = self.slides(path)[1][1][0]
        assert rows[0][6:9] == ["Leg (min)", "Hold (min)", "Arrive (UTC)"]
        first_leg = plan["time_to_segment"].iloc[1]
        assert float(rows[2][6]) == pytest.approx(first_leg, abs=0.06)
        assert rows[2][7] == "20"
        # The other exports give a hold two names; the briefing uses the second.
        names = generate_wp_names(len(plan) + 1, date=T0.date())
        assert [r[0] for r in rows[1:]] == [names[0], names[2], names[4]]
        assert rows[2][8] == f"{T0 + datetime.timedelta(minutes=7 + first_leg):%H:%M}"
        assert sum(float(r[6]) + float(r[7]) for r in rows[1:]) == pytest.approx(
            plan["time_to_segment"].sum(), abs=0.2)

    def test_coverage_across_180_degrees(self, joint):
        def lines(shape, area):
            return _coverage(joint, [shape], area).lines[-2:]

        plain = Polygon([(170.0, -17.0), (171.0, -17.1), (171.0, -16.8), (170.0, -16.8)])
        moved = translate(plain, 9.5)
        wrapped = Polygon([((x + 180) % 360 - 180, y) for x, y in moved.exterior.coords])
        study = translate(box(170.5, -17.5, 171.0, -16.0), 9.5)
        expected = lines(plain, translate(study, -9.5))
        assert expected[1] != "0.0% of the study area is covered."
        for shape in (wrapped, moved, translate(moved, -360)):
            assert lines(shape, study) == expected
            assert lines(shape, translate(study, -360)) == expected
        # One that spills past the opposite side of the world.
        for west in (-10.0, 0.0):
            assert lines(wrapped, box(west, -40, west + 10, 40))[1].startswith("0.0%")

    def test_coverage_of_a_real_swath_across_180_degrees(self, joint):
        areas = []
        for lon in (170.0, 179.5):
            line = FlightLine.start_length_azimuth(
                -17.0, lon, 100 * ureg.km, 90.0, altitude_msl=20_000 * FT, site_name="L")
            swath = generate_swath_polygon(line, AVIRIS3(), terrain_aware=False)
            areas.append(_coverage(joint, [swath], box(0, -20, 10, 0)).lines[-2:])
        assert areas[0] == areas[1]

    @pytest.mark.parametrize("area", [
        box(-180, -90, 180, 90),
        Polygon([(-180, 60), (-90, 60), (0, 60), (90, 60), (180, 60), (180, 90), (-180, 90)])])
    def test_study_area_round_the_world(self, joint, area):
        share = _coverage(joint, [box(0, 60, 90, 90)], area).lines[-1]
        assert share.startswith("25.0%" if area.bounds[1] == 60 else "1.7%")

    def test_study_area_in_distant_parts(self, joint):
        parts = MultiPolygon([box(0, 0, 1, 1), box(170, 0, 171, 1), box(-20, 0, -19, 1)])
        lines = _coverage(joint, [box(-20, 0, -19, 1), box(0, 0, 1, 1)], parts).lines
        assert lines[-1].startswith("66.7%")

    def test_self_crossing_study_area(self, joint):
        bow = Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])
        assert _coverage(joint, [box(0, 0, 1, 1)], bow).lines[-1].startswith("100.0%")
        for flat in (Polygon([(0, 0), (1, 1), (2, 2)]), Polygon()):
            with pytest.raises(HyPlanValueError, match="study area has no area"):
                _coverage(joint, [box(0, 0, 1, 1)], flat)

    def test_document(self, tmp_path, joint):
        docx = pytest.importorskip("docx")
        path = tmp_path / "b.docx"
        to_docx(joint, path, basemap=False)
        document = docx.Document(path)
        headings = [p.text for p in document.paragraphs if p.style.name == "Heading 1"]
        assert headings == [
            "Summary", "Map", "Altitude", "Sun elevation", "Waypoints: High",
            "Waypoints: Low", "Coverage", "Checks"]
        assert len(document.inline_shapes) == 3
        assert len(document.tables) == 3

    def test_bad_arguments(self, tmp_path, joint, p3):
        pytest.importorskip("pptx")
        path = tmp_path / "b.pptx"
        with pytest.raises(HyPlanValueError, match="Unknown sections: fuel"):
            to_pptx(joint, path, sections=["fuel"])
        with pytest.raises(HyPlanValueError, match="takeoff_time is required"):
            to_pptx(joint["Low"].plan, path, p3)
        with pytest.raises(HyPlanValueError, match="already has"):
            to_pptx(joint, path, p3)
