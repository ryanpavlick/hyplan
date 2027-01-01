"""Tests for reading Moving Lines workbooks."""

import datetime

import pytest

from hyplan.aircraft import NASA_ER2
from hyplan.exceptions import HyPlanValueError
from hyplan.exports import (
    extract_waypoints,
    generate_wp_names,
    to_excel,
    to_pilot_excel,
)
from hyplan.exports.excel import _sheet_names
from hyplan.flight_line import FlightLine
from hyplan.mission import Mission
from hyplan.moving_lines import (
    MovingLinesAnnotation,
    read_moving_lines,
    read_moving_lines_annotations,
    read_moving_lines_pattern,
)
from hyplan.planning import compute_flight_plan
from hyplan.units import ureg
from hyplan.waypoint import Waypoint

openpyxl = pytest.importorskip("openpyxl")

UTC = datetime.timezone.utc
TAKEOFF = datetime.datetime(2027, 6, 15, 16, 30, tzinfo=UTC)
# Moving Lines breaks its headers over two lines.
HEADER = [
    "WP", "Lat\n[+-90]", "Lon\n[+-180]", "Speed\n[m/s]", "delayT\n[min]", "Altitude\n[m]",
    "CumLegT\n[hh:mm]", "UTC\n[hh:mm]", "LocalT\n[hh:mm]", "LegT\n[hh:mm]", "Dist\n[km]",
    "CumDist\n[km]", "Dist\n[Nmi]", "CumDist\n[Nmi]", "Speed\n[kt]", "Altitude\n[kft]",
    "SZA\n[deg]", "AZI\n[deg]", "Bearing\n[deg]", "ClimbT\n[min]", "Comments", "WP names",
]


def workbook(tmp_path, *sheets, date=datetime.datetime(2027, 6, 15)):
    """Sheets of (title, rows); a row is a dict keyed by column letter."""
    book = openpyxl.Workbook()
    book.remove(book.active)
    for title, rows in sheets:
        sheet = book.create_sheet(title)
        sheet.append([*HEADER, None, None, None, date, "CAMP"])
        for i, row in enumerate(rows, start=2):
            sheet.cell(i, 1, i - 1)
            for letter, value in row.items():
                sheet[f"{letter}{i}"] = value
    path = tmp_path / "ml.xlsx"
    book.save(path)
    return path


def point(lat, lon, **more):
    return {"B": lat, "C": lon, "F": 5000, **more}


def test_layout_of_moving_lines(tmp_path):
    path = workbook(
        tmp_path,
        ("P3 flight", [
            point(36.0, -119.0, H=0.6875, V="H1501", U="start"),
            point("36 30.0N", "118 15.0W", E=5, D=150, O=291.6),
            point(36.5, 242.5),
        ]),
        ("Special_points", [point(1.0, 1.0)]),
        ("ER2", [point(35.0, -118.0, H=datetime.time(18, 0)), point(36.0, -118.0)]),
    )
    first, second = read_moving_lines(path)
    assert (first.name, first.campaign) == ("P3 flight", "CAMP")
    assert first.takeoff_time == TAKEOFF
    assert second.takeoff_time == TAKEOFF.replace(hour=18, minute=0)
    assert first.comments == ["start", "", ""]
    a, b, c = first.waypoints
    assert a.name == "H1501"
    assert (b.latitude, b.longitude) == pytest.approx((36.5, -118.25))
    assert b.delay.m_as("minute") == 5
    assert b.altitude_msl.m_as("meter") == 5000
    assert c.longitude == pytest.approx(-117.5)
    assert a.speed is None


def test_speeds_on_request(tmp_path):
    path = workbook(tmp_path, ("x", [
        point(36.0, -119.0, H=0.5), point(36.0, -118.0, O=300), point(36.0, -117.0, O=0)]))
    a, b, _ = read_moving_lines(path, use_speeds=True)[0].waypoints
    assert a.speed.m_as("knot") == pytest.approx(300)  # the speed of the leg that arrives
    assert b.speed is None


def test_start_after_midnight_and_missing_date(tmp_path):
    rows = [point(36.0, -119.0, H=1.25), point(37.0, -119.0)]
    flight, = read_moving_lines(workbook(tmp_path, ("x", rows)))
    assert flight.takeoff_time == datetime.datetime(2027, 6, 16, 6, 0, tzinfo=UTC)
    flight, = read_moving_lines(workbook(tmp_path, ("x", rows), date=None))
    assert flight.takeoff_time is None


def test_altitude_gaps(tmp_path):
    path = workbook(tmp_path, ("x", [
        {"B": 36.0, "C": -119.0, "P": 10}, {"B": 36.0, "C": -118.0}, {"B": None, "C": None}]))
    a, b = read_moving_lines(path)[0].waypoints
    assert a.altitude_msl.m_as("foot") == pytest.approx(10_000)
    assert b.altitude_msl == a.altitude_msl
    with pytest.raises(HyPlanValueError, match="row 2 has no altitude"):
        read_moving_lines(workbook(tmp_path, ("x", [{"B": 36.0, "C": -119.0}])))


def test_unreadable(tmp_path):
    with pytest.raises(HyPlanValueError, match=r"row 2.*'north'"):
        read_moving_lines(workbook(tmp_path, ("x", [point("north", -119.0)])))
    with pytest.raises(HyPlanValueError, match="no Moving Lines flight sheets"):
        read_moving_lines(workbook(tmp_path, ("Special_points", [])))


def test_sheet_without_waypoints(tmp_path, caplog):
    rows = [point(36.0, -119.0, H=0.5)]
    flight, = read_moving_lines(workbook(tmp_path, ("x", rows), ("empty one", [])))
    assert flight.name == "x"
    assert "'empty one'" in caplog.text
    with pytest.raises(HyPlanValueError, match="have no waypoints"):
        read_moving_lines(workbook(tmp_path, ("y", [])))


@pytest.mark.parametrize("cell, expected", [
    ("16:30", TAKEOFF),
    (" 16:30:20 ", TAKEOFF.replace(second=20)),
    ("30:00", datetime.datetime(2027, 6, 16, 6, 0, tzinfo=UTC)),
    (" ", None),
    (datetime.datetime(2027, 6, 14, 16, 30), TAKEOFF.replace(day=14)),
])
def test_start_time_forms(tmp_path, cell, expected):
    flight, = read_moving_lines(workbook(tmp_path, ("x", [point(36.0, -119.0, H=cell)])))
    assert flight.takeoff_time == expected


@pytest.mark.parametrize("cell", ["noon", "16:75", 1630])
def test_unreadable_start_time(tmp_path, cell):
    rows = [{"B": None}, point(36.0, -119.0, H=cell)]
    with pytest.raises(HyPlanValueError, match=f"'x' row 3.*{cell}"):
        read_moving_lines(workbook(tmp_path, ("x", rows)))
    # The times of later rows are not used.
    rows = [point(36.0, -119.0, H=0.6875), point(36.0, -118.0, H=cell)]
    assert read_moving_lines(workbook(tmp_path, ("x", rows)))[0].takeoff_time == TAKEOFF


@pytest.mark.parametrize("cell, expected", [
    (1.25, datetime.datetime(2027, 6, 16, 6, 0, tzinfo=UTC)),
    (datetime.datetime(2027, 6, 14, 16, 30), TAKEOFF.replace(day=14)),
])
def test_start_time_in_1904_book(tmp_path, cell, expected):
    path = tmp_path / "mac.xlsx"
    book = openpyxl.Workbook()
    book.epoch = openpyxl.utils.datetime.CALENDAR_MAC_1904
    book.active.append([*HEADER, datetime.datetime(2027, 6, 15), "CAMP"])
    book.active.append([1, 36.0, -119.0, None, None, 5000, None, cell])
    book.active["H2"].number_format = "hh:mm"
    book.save(path)
    assert read_moving_lines(path)[0].takeoff_time == expected


def test_bad_positions(tmp_path, caplog):
    for lat, message in ((95.0, "row 2: latitude 95"), ("36 75.0N", "row 2.*more than 60"),
                         ("nan", "row 2: cannot read")):
        with pytest.raises(HyPlanValueError, match=message):
            read_moving_lines(workbook(tmp_path, ("x", [point(lat, -119.0)])))
    flight, = read_moving_lines(workbook(tmp_path, ("x", [point(31.5, 35.5, F=-400)])))
    assert flight.waypoints[0].altitude_msl.m_as("meter") == 0
    assert "below sea level" in caplog.text


def special_points(tmp_path, *rows):
    """Rows of label, type, latitude, longitude, sheet and time."""
    book = openpyxl.Workbook()
    book.active.title = "Special_points"
    for row in (["Label"], *rows):
        book.active.append(row)
    path = tmp_path / "marks.xlsx"
    book.save(path)
    return read_moving_lines_annotations(path)


def test_annotation_rows(tmp_path):
    marks = special_points(
        tmp_path,
        ["deleted", "free_form", " ", " ", "A"],
        [None, "drop_sonde", "1 30.0N", 242.5, "A"],
        ["pg01_01", "polygon", 1, 1, "A"], ["pg01_02", "polygon", 2, 2, "A"],
        ["pg01_01", "polygon", 3, 3, "B"], [None, "polygon", 4, 4, "B"],
        [None, "polygon", 5, 5, "C"],
        ["pg02_01", "polygon", 6, 6, "C"], ["pg02_02", "polygon", 7, 7],
        ["pg03_01", "polygon", 8, 8],
    )
    assert [(m.label, m.kind, m.flight, m.points) for m in marks] == [
        ("", "drop_sonde", "A", [(1.5, -117.5)]),
        ("pg01", "polygon", "A", [(1, 1), (2, 2)]),
        ("pg01", "polygon", "B", [(3, 3), (4, 4)]),
        ("", "polygon", "C", [(5, 5)]),
        ("pg02", "polygon", "C", [(6, 6), (7, 7)]),
        ("pg03", "polygon", "", [(8, 8)]),
    ]


@pytest.mark.parametrize("cell, minutes", [
    (None, None), ("00:00", 0), ("01:30", 90), (0.0625, 90), (datetime.time(1, 30), 90),
    (datetime.timedelta(hours=25), 1500), (datetime.datetime(2027, 6, 15, 1, 30), None),
])
def test_annotation_time(tmp_path, cell, minutes):
    mark, = special_points(tmp_path, ["a", "free_form", 1, 2, "A", cell])
    assert mark.minutes == minutes


class TestPattern:
    TEXT = "# note\n% Dist=5\nazi,dist\n"

    def test_values_ignore_case(self):
        pattern = read_moving_lines_pattern("x.flt", self.TEXT)
        start = Waypoint(36.0, -119.0, 0.0, 5000 * ureg.meter)
        (a,), (b,) = (pattern.waypoints(start, {k: 50}) for k in ("dist", "Dist"))
        assert a.latitude == b.latitude == pytest.approx(36.4506, abs=1e-3)
        with pytest.raises(HyPlanValueError, match=r"no variable zzz.*Dist"):
            pattern.waypoints(start, {"zzz": 50})
        with pytest.raises(HyPlanValueError, match="sun_azimuth"):
            pattern.waypoints(start, {"azi": 50})

    def test_byte_order_mark(self, tmp_path):
        path = tmp_path / "x.flt"
        path.write_text(self.TEXT, encoding="utf-8-sig")
        plain = read_moving_lines_pattern(path, self.TEXT)
        assert read_moving_lines_pattern(path) == plain
        assert read_moving_lines_pattern(path, "\ufeff" + self.TEXT) == plain


def test_sheet_names():
    names = _sheet_names(["a/b", "A-b", "Special_points ", "x" * 40, "x" * 41, "y" * 30 + "'z", "", "History"])
    assert names == [
        "a-b", "A-b 2", "Special_points 2", "x" * 31, "x" * 29 + " 2", "y" * 30, "Flight Plan",
        "History 2"]
    assert _sheet_names(names) == names


def test_generated_names_stay_unique():
    assert len(set(generate_wp_names(150))) == 150


class TestRoundTrip:
    @pytest.fixture
    def er2(self):
        return NASA_ER2()

    @pytest.fixture
    def plan(self, er2):
        alt = 60_000 * ureg.feet
        lines = [
            FlightLine.start_length_azimuth(
                36.0 + 0.4 * i, -118.4 if i % 2 else -119.5, 100 * ureg.km,
                270.0 if i % 2 else 90.0, altitude_msl=alt, site_name=f"L{i}")
            for i in range(3)]
        hold = Waypoint(37.2, -118.0, 90.0, alt, delay=12 * ureg.minute, name="H")
        return compute_flight_plan(er2, [*lines, hold], takeoff_time=TAKEOFF)

    def test_written_file(self, tmp_path, er2, plan):
        path = tmp_path / "a.xlsx"
        to_excel(plan, str(path), aircraft=er2, takeoff_time=TAKEOFF, mission_name="CAMP")
        sheet = openpyxl.load_workbook(path).active
        assert sheet.title == "ER-2"
        header, *rows = list(sheet.iter_rows(values_only=True))
        assert header[27] == datetime.datetime(2027, 6, 15)
        assert header[28] == "CAMP"
        speed, legs = header.index("Speed [m/s]"), header.index("Dist [km]")
        assert all(row[speed] > 0 for row in rows)
        assert rows[0][legs] == 0
        assert rows[1][legs] == pytest.approx(plan["distance"].iloc[0] * 1.852)
        assert rows[-1][header.index("delayT [min]")] == pytest.approx(12)

    def test_back_again(self, tmp_path, er2, plan):
        path = tmp_path / "a.xlsx"
        to_excel(plan, str(path), aircraft=er2, takeoff_time=TAKEOFF, mission_name="CAMP")
        flight, = read_moving_lines(path)
        assert flight.takeoff_time == TAKEOFF
        again = compute_flight_plan(er2, flight.waypoints, takeoff_time=TAKEOFF)
        assert again["time_to_segment"].sum() == pytest.approx(
            plan["time_to_segment"].sum(), rel=0.02)
        assert again["end_lat"].iloc[-1] == pytest.approx(plan["end_lat"].iloc[-1])

    def test_pilots_file_is_refused(self, tmp_path, er2, plan):
        path = tmp_path / "p.xlsx"
        to_pilot_excel(plan, str(path), aircraft=er2, takeoff_time=TAKEOFF)
        with pytest.raises(HyPlanValueError, match="_for_pilots"):
            read_moving_lines(path)

    def test_takeoff_in_another_time_zone(self, tmp_path, plan):
        late = TAKEOFF.replace(day=16, hour=1)
        local = late.astimezone(datetime.timezone(datetime.timedelta(hours=-7)))
        cells = []
        for i, when in enumerate((late, local, late.replace(tzinfo=None))):
            path = tmp_path / f"{i}.xlsx"
            to_pilot_excel(plan, str(path), takeoff_time=when)
            cells.append(list(openpyxl.load_workbook(path).active.iter_rows(values_only=True)))
        assert cells[0] == cells[1] == cells[2]
        assert "2027-06-16" in cells[0][0][0]
        assert cells[0][2][5] == datetime.time(1, 30)

    def test_names_after_a_hold(self, tmp_path, er2):
        alt = 60_000 * ureg.feet
        plan = compute_flight_plan(er2, [
            Waypoint(36.0, -119.0, 90.0, alt),
            Waypoint(36.0, -118.0, 90.0, alt, delay=12 * ureg.minute),
            Waypoint(36.0, -116.0, 90.0, alt)], takeoff_time=TAKEOFF)
        path = tmp_path / "a.xlsx"
        to_excel(plan, str(path), takeoff_time=TAKEOFF)
        points = read_moving_lines(path)[0].waypoints
        to_pilot_excel(plan, str(path), takeoff_time=TAKEOFF)
        table = extract_waypoints(plan)
        names = [row[1] for row in openpyxl.load_workbook(path).active.iter_rows(
            min_row=3, max_row=2 + len(table), values_only=True)]
        where = dict(zip(names, zip(table["lat"], table["lon"], strict=True), strict=True))
        assert len(where) == len(table)  # no name is used twice
        assert len(points) == len(table) - 1
        for p in points:
            assert (p.latitude, p.longitude) == pytest.approx(where[p.name])
        assert points[-1].name == names[-1]

    def test_annotations(self, tmp_path, plan):
        mission = Mission("=2027 x")
        mission.add_plan("Special_points", plan, TAKEOFF)
        mission.add_plan("b", plan, TAKEOFF)
        path = tmp_path / "m.xlsx"
        mission.to_excel(path)
        assert [f.name for f in read_moving_lines(path)] == ["Special_points 2", "b"]
        marks = [
            MovingLinesAnnotation("=x", "free_form", [(1.0, 2.0)], "b", "=c note", None),
            MovingLinesAnnotation("", "drop_sonde", [(3.0, 4.0)], "b", "http://a.b", 0.0),
            MovingLinesAnnotation("{=x}", "drop_sonde", [(3.0, 4.0)], "b", "", 90.0),
        ]
        mission.to_excel(path, annotations=marks)
        assert read_moving_lines_annotations(path) == marks
        flights = read_moving_lines(path)
        assert [f.name for f in flights] == ["Special_points 2", "b"]
        assert flights[0].campaign == "=2027 x"
        to_pilot_excel(plan, str(path), mission_name="=1+1")
        book = openpyxl.load_workbook(path)
        assert not [c for row in book.active.iter_rows() for c in row if c.data_type == "f"]
