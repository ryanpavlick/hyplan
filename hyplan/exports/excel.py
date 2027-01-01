"""Excel exports for hyplan flight plans.

Two formats:

* :func:`to_excel` — full 27-column MovingLines working format, used for
  round-tripping with the MovingLines tool.
* :func:`to_pilot_excel` — simplified pilot-facing layout matching the
  MovingLines ``_for_pilots.xlsx`` format.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Sequence
from typing import Any

import geopandas as gpd

from ..geometry import (
    dd_to_ddm,
    dd_to_ddms,
    dd_to_foreflight_oneline,
    dd_to_nddmm,
    magnetic_declination,
    true_to_magnetic,
)
from ..units import ureg
from ._common import (
    _compute_solar_azimuth,
    _compute_sza,
    _naive_utc,
    _safe_float,
    _utc_fraction,
    extract_waypoints,
    generate_wp_names,
)

__all__ = ["to_excel", "to_pilot_excel"]

_KT_TO_MPS = ureg.Quantity(1.0, "knot").m_as("meter/second")
# Names and comments stay text, even if they look like a formula or a link.
_BOOK_OPTIONS = {
    "nan_inf_to_errors": True, "strings_to_formulas": False, "strings_to_urls": False}


# ---------------------------------------------------------------------------
# Full working Excel  (MovingLines ``write_to_excel`` layout)
# ---------------------------------------------------------------------------

def to_excel(
    plan: gpd.GeoDataFrame,
    filepath: str,
    aircraft: object = None,
    takeoff_time: datetime.datetime | None = None,
    mission_name: str = "",
) -> None:
    """Write a full MovingLines-compatible working Excel file.

    The file can be opened and edited in MovingLines, then read back with
    :func:`~hyplan.moving_lines.read_moving_lines`.  As MovingLines does,
    each row gives the speed, distance and time of the leg arriving at it,
    and holds are written as that waypoint's ``delayT``.

    The ``HdWind`` columns come from the plan's ``tailwind_kts`` (written for
    flight lines by wind-aware plans), and the speed columns are airspeed
    where it is known and ground speed otherwise.  ``ClimbT`` and turn times
    are left at 0; MovingLines recalculates them, so its times will differ
    somewhat from HyPlan's.

    Args:
        plan: Flight plan GeoDataFrame from ``compute_flight_plan()``.
        filepath: Output ``.xlsx`` path.
        aircraft: Optional Aircraft object.  Names the sheet, which is how
            MovingLines recognizes the aircraft.
        takeoff_time: Datetime of takeoff, in UTC unless it has a time zone.  If *None*, times are shown
            as elapsed minutes from 00:00 UTC under today's date, and the
            file reads back as a flight that starts then.
        mission_name: Campaign / mission name string.
    """
    sheet = getattr(aircraft, "aircraft_type", "") or "Flight Plan"
    _write_working_book(filepath, [(sheet, plan, takeoff_time)], mission_name)


_SPECIAL_HEADERS = (
    "Label", "Type", "Lat[deg]", "Lon[deg]", "Aircraft_tab", "CumLegT[hh:mm]",
    "LegT[hh:mm]", "LegDist[km]", "Comment", "NearestWP", "WPDist[km]",
)
_WORKING_HEADERS = (
    "WP", "Lat [+-90]", "Lon [+-180]", "Speed [m/s]", "delayT [min]",
    "Altitude [m]", "CumLegT [hh:mm]", "UTC [hh:mm]", "LocalT [hh:mm]",
    "LegT [hh:mm]", "Dist [km]", "CumDist [km]", "Dist [Nmi]",
    "CumDist [Nmi]", "Speed [kt]", "Altitude [kft]", "SZA [deg]",
    "AZI [deg]", "Bearing [deg]", "ClimbT [min]", "Comments",
    "WP names", "HdWind [kt]", "HdWind [m/s]", "Turn type", "TurnT [min]",
    "TimePt [hh:mm]",
)


def working_rows(plan: gpd.GeoDataFrame) -> list[dict[str, Any]]:
    """Waypoint rows in the MovingLines convention.

    Speed, distance and time on a row describe the leg that *arrives* there,
    and a hold is the ``delay_min`` of the waypoint it is flown at.  ``wp`` is
    the number of the same point in ``extract_waypoints``, where a hold takes
    two rows.  Name points by it, so that every export uses the same names.
    """
    rows: list[dict[str, Any]] = []
    elapsed = 0.0
    for wp, (_, seg) in enumerate(plan.iterrows(), start=1):
        alt_ft = _safe_float(seg.get("start_altitude"), field="start_altitude")
        end_ft = _safe_float(seg.get("end_altitude"), field="end_altitude")
        minutes = _safe_float(seg.get("time_to_segment"))
        if not rows:
            rows.append({
                "wp": 0,
                "lat": seg["start_lat"], "lon": seg["start_lon"], "alt_ft": alt_ft,
                "heading": 0.0, "speed_kt": 0.0, "headwind_kt": 0.0,
                "dist_nm": 0.0, "leg_min": 0.0, "delay_min": 0.0,
                "elapsed_min": 0.0, "comment": "",
            })
        elapsed += minutes
        rows[-1]["heading"] = _safe_float(seg.get("start_heading"))
        in_place = (
            abs(seg["end_lat"] - seg["start_lat"]) < 1e-6
            and abs(seg["end_lon"] - seg["start_lon"]) < 1e-6
            and abs(end_ft - alt_ft) < 1.0
        )
        if in_place:
            here = rows[-1]
            here["delay_min"] += minutes
            if len(rows) > 1:  # the first row's UTC is the start time
                here["leg_min"] += minutes
                here["elapsed_min"] = elapsed
            continue
        dist_nm = _safe_float(seg.get("distance"))
        headwind_kt = -_safe_float(seg.get("tailwind_kts")) or 0.0
        ground_kt = dist_nm / (minutes / 60.0) if minutes > 0 else 0.0
        rows.append({
            "wp": wp,
            "lat": seg["end_lat"], "lon": seg["end_lon"], "alt_ft": end_ft,
            "heading": _safe_float(seg.get("end_heading")),
            # MovingLines subtracts the headwind from this speed.
            "speed_kt": ground_kt + headwind_kt, "headwind_kt": headwind_kt,
            "dist_nm": dist_nm, "leg_min": minutes, "delay_min": 0.0,
            "elapsed_min": elapsed, "comment": seg.get("segment_type") or "",
        })
    if len(rows) > 1:
        rows[0]["speed_kt"] = rows[1]["speed_kt"]
    return rows


def _sheet_names(names: Sequence[str]) -> list[str]:
    """The sheet names used for *names*: allowed by Excel, and all different.

    Names that came from here are returned unchanged.
    """
    used = {"special_points", "history"}  # the sheet of marks, and one Excel keeps for itself
    sheets = []
    for name in names:
        base = re.sub(r"[\[\]:*?/\\]", "-", name).strip("' ")[:31].rstrip("' ") or "Flight Plan"
        sheet, n = base, 2
        while sheet.lower() in used:
            suffix = f" {n}"
            sheet, n = base[:31 - len(suffix)] + suffix, n + 1
        used.add(sheet.lower())
        sheets.append(sheet)
    return sheets


def _write_working_book(
    filepath: str,
    flights: Sequence[tuple[str, gpd.GeoDataFrame, datetime.datetime | None]],
    mission_name: str,
    special_points: Sequence[Sequence[Any]] = (),
) -> None:
    """Write one MovingLines sheet per ``(sheet name, plan, takeoff time)``.

    Names Excel does not allow are changed as :func:`_sheet_names` does.

    ``special_points`` are rows for its sheet of annotations: label, type
    (``drop_sonde``, ``free_form`` or ``polygon``), latitude, longitude,
    sheet name, minutes after takeoff or None, and comment.
    """
    import xlsxwriter

    wb = xlsxwriter.Workbook(filepath, _BOOK_OPTIONS)
    font = {"font_size": 12, "font_name": "Aptos Narrow"}
    formats = {
        "header": wb.add_format({
            **font, "bold": True, "bg_color": "#4472C4", "font_color": "white"}),
        "text": wb.add_format(font),
        "date": wb.add_format({**font, "num_format": "yyyy-mm-dd"}),
    }
    for key, num_format in (
        ("time", "hh:mm"), ("dec", "0.0"), ("dec2", "0.00"), ("int", "0"),
    ):
        formats[key] = wb.add_format({**font, "num_format": num_format})
    sheets = _sheet_names([name for name, _, _ in flights])
    for sheet, (_, plan, takeoff_time) in zip(sheets, flights, strict=True):
        _write_working_sheet(
            wb.add_worksheet(sheet), formats, plan, takeoff_time, mission_name)
    if special_points:
        ws = wb.add_worksheet("Special_points")
        for col, header in enumerate(_SPECIAL_HEADERS):
            ws.write(0, col, header, formats["header"])
        for i, (label, kind, lat, lon, sheet, minutes, comment) in enumerate(
                special_points, start=1):
            clock = "" if minutes is None else f"{int(minutes // 60):02d}:{int(minutes % 60):02d}"
            for col, value in enumerate(
                    (label, kind, lat, lon, sheet, clock, "00:00", 0.0, comment, "", 0.0)):
                ws.write(i, col, value, formats["text"])
    wb.close()


def _write_working_sheet(
    ws: Any,
    formats: dict[str, Any],
    plan: gpd.GeoDataFrame,
    takeoff_time: datetime.datetime | None,
    mission_name: str,
) -> None:
    takeoff_time = _naive_utc(takeoff_time)
    base_min = 0.0
    if takeoff_time is not None:
        base_min = (
            takeoff_time.hour * 60 + takeoff_time.minute + takeoff_time.second / 60.0)

    for col, header in enumerate(_WORKING_HEADERS):
        ws.write(0, col, header, formats["header"])
    ws.freeze_panes(1, 0)

    rows = working_rows(plan)
    names = generate_wp_names(
        len(plan) + 1, date=takeoff_time.date() if takeoff_time else None)
    cum_nm = 0.0
    for i, row in enumerate(rows):
        cum_nm += row["dist_nm"]
        utc_min = base_min + row["elapsed_min"]
        sza = azi = -9999.0
        if takeoff_time is not None:
            when = takeoff_time + datetime.timedelta(minutes=row["elapsed_min"])
            sza = _compute_sza(row["lat"], row["lon"], when)
            azi = _compute_solar_azimuth(row["lat"], row["lon"], when)
        cells: list[tuple[Any, str]] = [
            (i + 1, "int"),
            (row["lat"], "text"),
            (row["lon"], "text"),
            (row["speed_kt"] * _KT_TO_MPS, "dec2"),
            (row["delay_min"], "dec"),
            (row["alt_ft"] * 0.3048, "dec"),
            (_utc_fraction(row["elapsed_min"]), "time"),
            (_utc_fraction(utc_min), "time"),
            # Approximate local time, from longitude.
            (_utc_fraction((utc_min + row["lon"] * 4.0) % 1440), "time"),
            (_utc_fraction(row["leg_min"]), "time"),
            (row["dist_nm"] * 1.852, "dec"),
            (cum_nm * 1.852, "dec"),
            (row["dist_nm"], "dec"),
            (cum_nm, "dec"),
            (row["speed_kt"], "dec"),
            (row["alt_ft"] / 1000.0, "dec"),
            (sza, "dec"),
            (azi, "dec"),
            (row["heading"], "dec"),
            (0.0, "dec"),
            (row["comment"], "text"),
            (names[row["wp"]], "text"),
            (row["headwind_kt"], "dec"),
            (row["headwind_kt"] * _KT_TO_MPS, "dec"),
            (" ", "text"),
            (0.0, "dec"),
        ]
        for col, (value, style) in enumerate(cells):
            ws.write(i + 1, col, value, formats[style])

    # MovingLines finds the flight date by looking for a date cell in row 1,
    # and reads the campaign from the cell after it.
    first = len(_WORKING_HEADERS)
    date = takeoff_time.date() if takeoff_time else datetime.date.today()
    ws.write_datetime(
        0, first, datetime.datetime(date.year, date.month, date.day), formats["date"])
    ws.set_column(first, first, 12)
    ws.write(0, first + 1, mission_name, formats["text"])
    ws.write(0, first + 2, "Created with", formats["text"])
    ws.write(1, first + 2, "hyplan", formats["text"])


# ---------------------------------------------------------------------------
# Pilot Excel  (MovingLines ``save2xl_for_pilots_xlswriter`` layout)
# ---------------------------------------------------------------------------

def to_pilot_excel(
    plan: gpd.GeoDataFrame,
    filepath: str,
    aircraft: object = None,
    takeoff_time: datetime.datetime | None = None,
    mission_name: str = "",
    coord_format: str = "DD MM",
    include_mag_heading: bool = False,
) -> None:
    """Write a simplified pilot-facing Excel file.

    Matches the MovingLines ``_for_pilots.xlsx`` format.

    Args:
        plan: Flight plan GeoDataFrame from ``compute_flight_plan()``.
        filepath: Output ``.xlsx`` path.
        aircraft: Optional Aircraft object for metadata (type, tail number).
        takeoff_time: Datetime of takeoff, in UTC unless it has a time zone.
        mission_name: Campaign / mission name.
        coord_format: Coordinate display format — one of
            ``'DD MM'``, ``'DD MM SS'``, ``'NDDD MM.SS'``.
        include_mag_heading: Include a magnetic heading column. Requires the
            optional ``geomag`` package (``pip install hyplan[mag]``); off by
            default so the export works in conda-only installs.
    """
    import xlsxwriter

    takeoff_time = _naive_utc(takeoff_time)
    wps = extract_waypoints(plan)
    wp_names = generate_wp_names(
        len(wps),
        date=takeoff_time.date() if takeoff_time else None,
    )

    if takeoff_time:
        base_minutes = takeoff_time.hour * 60 + takeoff_time.minute + takeoff_time.second / 60.0
    else:
        base_minutes = 0.0

    wb = xlsxwriter.Workbook(filepath, _BOOK_OPTIONS)
    ws = wb.add_worksheet("Pilots")

    # Title row
    title_fmt = wb.add_format({
        "bold": True, "font_size": 24, "font_color": "white",
        "bg_color": "#4472C4", "font_name": "Aptos Narrow",
    })
    aircraft_name = ""
    if aircraft:
        aircraft_name = getattr(aircraft, "aircraft_type", "")
        tail = getattr(aircraft, "tail_number", "")
        if tail:
            aircraft_name += f" ({tail})"

    date_str = (takeoff_time.strftime("%Y-%m-%d") if takeoff_time
                else datetime.date.today().strftime("%Y-%m-%d"))
    title = f"{mission_name}  {aircraft_name}  {date_str}".strip()
    ws.merge_range(0, 0, 0, 6, title, title_fmt)

    # Header row
    hdr_fmt = wb.add_format({
        "bold": True, "bg_color": "#4472C4", "font_color": "white",
        "font_size": 12, "font_name": "Aptos Narrow",
    })
    headers = ["WP", "WP name", "Lat", "Lon", "Altitude [kft]", "UTC [hh:mm]"]
    if include_mag_heading:
        headers.append("Mag Heading [deg]")
    headers.append("Comments")

    for col, h in enumerate(headers):
        ws.write(1, col, h, hdr_fmt)

    ws.freeze_panes(2, 0)

    # Alternating row formats
    fmt_even = wb.add_format({
        "font_size": 12, "font_name": "Aptos Narrow", "bg_color": "#D6E4F0",
    })
    fmt_odd = wb.add_format({
        "font_size": 12, "font_name": "Aptos Narrow",
    })
    time_even = wb.add_format({
        "font_size": 12, "font_name": "Aptos Narrow", "bg_color": "#D6E4F0",
        "num_format": "hh:mm",
    })
    time_odd = wb.add_format({
        "font_size": 12, "font_name": "Aptos Narrow",
        "num_format": "hh:mm",
    })
    dec_even = wb.add_format({
        "font_size": 12, "font_name": "Aptos Narrow", "bg_color": "#D6E4F0",
        "num_format": "0.00",
    })
    dec_odd = wb.add_format({
        "font_size": 12, "font_name": "Aptos Narrow",
        "num_format": "0.00",
    })
    hdg_even = wb.add_format({
        "font_size": 12, "font_name": "Aptos Narrow", "bg_color": "#D6E4F0",
        "num_format": "0.0",
    })
    hdg_odd = wb.add_format({
        "font_size": 12, "font_name": "Aptos Narrow",
        "num_format": "0.0",
    })

    # Coordinate formatter
    if coord_format == "DD MM SS":
        coord_fn = dd_to_ddms
    elif coord_format == "NDDD MM.SS":
        coord_fn = dd_to_nddmm
    else:
        coord_fn = dd_to_ddm

    for idx, (_, wp) in enumerate(wps.iterrows()):
        row = idx + 2
        cf = fmt_even if idx % 2 == 0 else fmt_odd
        tf = time_even if idx % 2 == 0 else time_odd
        df = dec_even if idx % 2 == 0 else dec_odd
        hf = hdg_even if idx % 2 == 0 else hdg_odd

        lat_s, lon_s = coord_fn(wp["lat"], wp["lon"])
        utc_min = base_minutes + wp["cum_time_min"]

        col = 0
        ws.write(row, col, int(wp["wp"]), cf)
        col += 1
        ws.write(row, col, wp_names[idx] if idx < len(wp_names) else "", cf)
        col += 1
        ws.write(row, col, lat_s, cf)
        col += 1
        ws.write(row, col, lon_s, cf)
        col += 1
        ws.write(row, col, wp["alt_kft"] or 0, df)
        col += 1
        ws.write(row, col, _utc_fraction(utc_min), tf)
        col += 1

        if include_mag_heading:
            dec = magnetic_declination(wp["lat"], wp["lon"])
            mag_hdg = true_to_magnetic(wp["heading"], dec)
            ws.write(row, col, mag_hdg, hf)
            col += 1

        comment = wp["segment_type"]
        ws.write(row, col, comment, cf)

    # ForeFlight one-liner footer
    footer_row = len(wps) + 3
    ws.write(footer_row, 0, "One line waypoints for foreflight:", wb.add_format({"bold": True}))
    oneline_parts = []
    for _, wp in wps.iterrows():
        oneline_parts.append(dd_to_foreflight_oneline(wp["lat"], wp["lon"]))
    ws.write(footer_row + 1, 0, " ".join(oneline_parts))

    # Metadata
    meta_col = len(headers) + 1
    ws.write(1, meta_col, date_str)
    ws.write(1, meta_col + 1, mission_name)
    ws.write(1, meta_col + 2, "Created with")
    ws.write(1, meta_col + 3, "hyplan")

    wb.close()
