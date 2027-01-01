"""Flight briefings as PowerPoint slides or Word documents.

Both hold the same pages: summary, map, altitude, sun, each flight's
waypoints, coverage, and checks.  Needs the ``briefing`` extra
(``pip install hyplan[briefing]``).
"""

from __future__ import annotations

import datetime
import io
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import shapely

from ..exceptions import HyPlanRuntimeError, HyPlanValueError
from ..units import ureg
from ._common import generate_wp_names
from .excel import working_rows

if TYPE_CHECKING:
    from ..aircraft import Aircraft
    from ..mission import Mission
    from ..planning import PlanIssue

__all__ = ["SECTIONS", "to_docx", "to_pptx"]

SECTIONS = ("summary", "map", "altitude", "sun", "waypoints", "coverage", "checks")

_ROWS_PER_SLIDE = 14


@dataclass
class _Page:
    """One slide or document section."""

    title: str
    figure: bytes | None = None
    table: list[list[str]] = field(default_factory=list)
    """Header row, then data."""
    lines: list[str] = field(default_factory=list)
    alt_text: str = ""


def to_pptx(
    plan: gpd.GeoDataFrame | Mission,
    filepath: str | Path,
    aircraft: Aircraft | None = None,
    takeoff_time: datetime.datetime | None = None,
    mission_name: str = "",
    *,
    sections: Sequence[str] = SECTIONS,
    basemap: bool = True,
    swaths: Sequence[Any] | None = None,
    study_area: Any = None,
    issues: dict[str, list[PlanIssue]] | None = None,
) -> None:
    """Write a briefing as PowerPoint slides.

    Args:
        plan: A flight plan, or a :class:`~hyplan.mission.Mission` for
            several aircraft.
        filepath: Output ``.pptx`` path.
        aircraft: Aircraft for a single plan.  Without it, endurance and
            ceiling are not checked.
        takeoff_time: UTC takeoff time; required for a single plan.
        mission_name: Title.  Defaults to the mission's name.
        sections: Pages to include, from ``SECTIONS``.
        basemap: Draw coastlines and borders on the map (needs cartopy).
        swaths: Sensor coverage polygons, for example from
            :func:`~hyplan.swath.generate_swath_polygon`.
        study_area: Polygon that the swaths are meant to cover.  A side longer
            than 180 degrees of longitude is taken the short way round.
        issues: Results of ``Mission.check``, if you have run it with
            other settings, such as a terrain check.  Keys are flight names;
            a single plan's is its aircraft type, or ``"Flight"``.
    """
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
        from pptx.util import Inches, Pt
    except ImportError as e:
        raise _missing("python-pptx") from e

    title, subtitle, pages = _pages(
        plan, aircraft, takeoff_time, mission_name, sections, basemap, swaths, study_area, issues)
    ink, muted = (
        RGBColor(*rgb)  # type: ignore[no-untyped-call]  # python-pptx is partly typed
        for rgb in ((0x19, 0x19, 0x19), (0x66, 0x66, 0x66)))
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    deck.core_properties.title = title
    deck.core_properties.author = "HyPlan"
    layouts = deck.slide_layouts

    def place(shape: Any, left: float, top: float, width: float, height: float) -> None:
        shape.left, shape.top = Inches(left), Inches(top)
        shape.width, shape.height = Inches(width), Inches(height)

    def write(shape: Any, text: str, size: float, color: Any, bold: bool = False) -> None:
        shape.text_frame.text = text
        for paragraph in shape.text_frame.paragraphs:
            paragraph.alignment = PP_ALIGN.LEFT
            for run in paragraph.runs:
                run.font.size, run.font.bold, run.font.color.rgb = Pt(size), bold, color

    cover = deck.slides.add_slide(layouts[0])
    place(cover.shapes.title, 0.8, 2.3, 11.7, 1.5)
    write(cover.shapes.title, title, 40, ink, bold=True)
    cover.shapes.title.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
    place(cover.placeholders[1], 0.8, 3.9, 11.7, 1.0)
    write(cover.placeholders[1], subtitle, 20, muted)

    def slide(page: _Page, part: str = "") -> Any:
        new = deck.slides.add_slide(layouts[1] if page.lines else layouts[5])
        place(new.shapes.title, 0.6, 0.35, 12.1, 0.8)
        write(new.shapes.title, page.title + part, 28, ink, bold=True)
        new.shapes.title.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        return new

    for page in pages:
        if page.table:
            header, body = page.table[0], page.table[1:]
            chunks = [
                body[i:i + _ROWS_PER_SLIDE] for i in range(0, len(body), _ROWS_PER_SLIDE)]
            for n, chunk in enumerate(chunks, start=1):
                part = f" ({n} of {len(chunks)})" if len(chunks) > 1 else ""
                new = slide(page, part)
                shape = new.shapes.add_table(
                    len(chunk) + 1, len(header), Inches(0.6), Inches(1.35),
                    Inches(12.1), Inches(0.38 * (len(chunk) + 1)))
                shares = _column_shares(page.table)
                for column, share in zip(shape.table.columns, shares, strict=True):
                    column.width = Inches(12.1 * share)
                for i, row in enumerate([header, *chunk]):
                    for j, text in enumerate(row):
                        cell = shape.table.cell(i, j)
                        cell.margin_top = cell.margin_bottom = Inches(0.03)
                        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                        cell.text = text
                        paragraph = cell.text_frame.paragraphs[0]
                        paragraph.font.size = Pt(12)
                        if _is_number(body[0][j]):
                            paragraph.alignment = PP_ALIGN.RIGHT
            continue
        new = slide(page)
        if page.figure is not None:
            picture = new.shapes.add_picture(io.BytesIO(page.figure), Inches(0.6), Inches(1.35))
            scale = min(Inches(12.1) / picture.width, Inches(5.8) / picture.height)
            picture.width, picture.height = (
                int(picture.width * scale), int(picture.height * scale))
            picture.left = int((deck.slide_width - picture.width) / 2)
            picture._element.nvPicPr.cNvPr.set("descr", page.alt_text)
        if page.lines:
            body_box = new.placeholders[1]
            place(body_box, 0.6, 1.35, 12.1, 5.6)
            write(body_box, "\n".join(page.lines), 18 if len(page.lines) <= 12 else 14, ink)
    deck.save(str(filepath))


def to_docx(
    plan: gpd.GeoDataFrame | Mission,
    filepath: str | Path,
    aircraft: Aircraft | None = None,
    takeoff_time: datetime.datetime | None = None,
    mission_name: str = "",
    *,
    sections: Sequence[str] = SECTIONS,
    basemap: bool = True,
    swaths: Sequence[Any] | None = None,
    study_area: Any = None,
    issues: dict[str, list[PlanIssue]] | None = None,
) -> None:
    """Write a briefing as a Word document.

    Takes the same arguments as :func:`to_pptx`.
    """
    try:
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement
        from docx.shared import Inches, Pt
    except ImportError as e:
        raise _missing("python-docx") from e

    title, subtitle, pages = _pages(
        plan, aircraft, takeoff_time, mission_name, sections, basemap, swaths, study_area, issues)
    document = Document()
    for part in document.sections:
        part.left_margin = part.right_margin = Inches(0.8)
        part.top_margin = part.bottom_margin = Inches(0.8)
    width = (document.sections[0].page_width or Inches(8.5)) - 2 * Inches(0.8)
    document.core_properties.title = title
    document.core_properties.author = "HyPlan"
    document.add_heading(title, level=0)
    document.add_paragraph(subtitle)
    for page in pages:
        document.add_heading(page.title, level=1)
        if page.figure is not None:
            picture = document.add_picture(io.BytesIO(page.figure), width=width)
            picture._inline.docPr.set("descr", page.alt_text)
        if page.table:
            table = document.add_table(len(page.table), len(page.table[0]))
            table.style = "Light Grid Accent 1"
            table.autofit = False
            repeat = OxmlElement("w:tblHeader")
            table.rows[0]._tr.get_or_add_trPr().append(repeat)
            shares = _column_shares(page.table, wrap=True)
            for column, share in zip(table.columns, shares, strict=True):
                column.width = int(width * share)
            for i, (row, cells) in enumerate(zip(page.table, table.rows, strict=True)):
                keep = OxmlElement("w:cantSplit")
                cells._tr.get_or_add_trPr().append(keep)
                for j, (text, cell) in enumerate(zip(row, cells.cells, strict=True)):
                    cell.width = int(width * shares[j])
                    paragraph = cell.paragraphs[0]
                    run = paragraph.add_run(text)
                    run.font.size, run.font.bold = Pt(8.5), i == 0
                    if _is_number(page.table[1][j]):
                        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        for line in page.lines:
            document.add_paragraph(line, style="List Bullet")
    document.save(str(filepath))


def _missing(package: str) -> HyPlanRuntimeError:
    return HyPlanRuntimeError(
        f"Briefings need {package}: pip install hyplan[briefing]")


def _is_number(text: str) -> bool:
    try:
        float(text.replace(",", ""))
    except ValueError:
        return False
    return True


def _column_shares(table: list[list[str]], wrap: bool = False) -> list[float]:
    """Column widths as shares of the table, from the longest text in each.

    With ``wrap``, only whole words have to fit on a line.
    """
    def size(text: str) -> int:
        return max((len(word) for word in text.split()), default=0) + 2 if wrap else len(text)

    longest = [
        max(7 if wrap else 9, *(min(size(row[j]), 24) for row in table))
        for j in range(len(table[0]))]
    return [n / sum(longest) for n in longest]


# ----------------------------------------------------------------------
# Content
# ----------------------------------------------------------------------

def _pages(
    plan: gpd.GeoDataFrame | Mission,
    aircraft: Aircraft | None,
    takeoff_time: datetime.datetime | None,
    mission_name: str,
    sections: Sequence[str],
    basemap: bool,
    swaths: Sequence[Any] | None,
    study_area: Any,
    issues: dict[str, list[PlanIssue]] | None,
) -> tuple[str, str, list[_Page]]:
    from .. import plotting
    from ..mission import Mission

    if unknown := [s for s in sections if s not in SECTIONS]:
        raise HyPlanValueError(
            f"Unknown sections: {', '.join(unknown)}.  Choose from {', '.join(SECTIONS)}.")
    if isinstance(plan, Mission):
        if aircraft is not None or takeoff_time is not None:
            raise HyPlanValueError(
                "A Mission already has aircraft and takeoff times; leave them out.")
        mission = plan
    else:
        if takeoff_time is None:
            raise HyPlanValueError("takeoff_time is required for a single flight plan.")
        mission = Mission(mission_name)
        mission.add_plan(
            aircraft.aircraft_type if aircraft else "Flight", plan, takeoff_time, aircraft)
    if len(mission) == 0:
        raise HyPlanValueError("The mission has no flights.")
    title = mission_name or mission.name or "Flight briefing"
    first = min(f.takeoff_time for f in mission)
    last = max(f.landing_time for f in mission)
    plural = "s" if len(mission) > 1 else ""
    dated = first.date() != last.date()
    when = (
        f"{first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M}" if dated
        else f"{first:%Y-%m-%d}, {first:%H:%M} to {last:%H:%M}")
    subtitle = f"{when} UTC, {len(mission)} flight{plural}"
    pages: list[_Page] = []
    for section in sections:
        if section == "summary":
            pages.append(_summary(mission, dated))
        elif section == "map":
            pages.append(_Page(
                "Map", _png(plotting.plot_mission_map(mission, basemap, swaths, study_area)),
                alt_text="Map of the planned flight tracks"))
        elif section == "altitude":
            pages.append(_Page(
                "Altitude", _png(plotting.plot_mission_altitude(mission)),
                alt_text="Altitude against UTC time for each flight"))
        elif section == "sun":
            pages.append(_Page(
                "Sun elevation", _png(plotting.plot_mission_sun(mission)),
                alt_text="Sun elevation at the aircraft against UTC time"))
        elif section == "waypoints":
            pages += [_waypoints(f, len(mission) > 1, dated) for f in mission]
        elif section == "coverage":
            pages.append(_coverage(mission, swaths, study_area))
        else:
            pages.append(_checks(mission, issues, dated))
    return title, subtitle, pages


def _png(drawn: tuple[Any, Any]) -> bytes:
    import matplotlib.pyplot as plt

    buffer = io.BytesIO()
    drawn[0].savefig(buffer, format="png", dpi=200)
    plt.close(drawn[0])
    return buffer.getvalue()


def _clock(time: datetime.datetime, dated: bool) -> str:
    """Hours and minutes, with the date if the mission covers several days."""
    return f"{time:%m-%d %H:%M}" if dated else f"{time:%H:%M}"


def _summary(mission: Mission, dated: bool) -> _Page:
    table = [["Flight", "Aircraft", "Takeoff (UTC)", "Landing (UTC)", "Hours",
              "Distance (nmi)", "Top altitude (ft)"]]
    for row in mission.summary().itertuples():
        table.append([
            row.flight, row.aircraft or "Not given", _clock(row.takeoff, dated),
            _clock(row.landing, dated),
            f"{row.hours:.1f}", f"{row.distance_nmi:,.0f}", f"{row.max_altitude_ft:,.0f}"])
    return _Page("Summary", table=table)


def _waypoints(flight: Any, several: bool, dated: bool) -> _Page:
    table = [["Name", "Latitude", "Longitude", "Altitude (ft)", "Heading", "Leg (nmi)",
              "Leg (min)", "Hold (min)", "Arrive (UTC)", "Arriving by"]]
    rows = working_rows(flight.plan)
    names = generate_wp_names(len(flight.plan) + 1, date=flight.takeoff_time.date())
    for i, row in enumerate(rows):
        # Moving Lines counts a hold in the leg before it, except at the start.
        hold = row["delay_min"] if i else 0.0
        when = flight.takeoff_time + datetime.timedelta(minutes=row["elapsed_min"] - hold)
        table.append([
            names[row["wp"]], f"{row['lat']:.4f}", f"{row['lon']:.4f}", f"{row['alt_ft']:,.0f}",
            f"{row['heading'] % 360:.0f}", f"{row['dist_nm']:.1f}", f"{row['leg_min'] - hold:.1f}",
            f"{row['delay_min']:.0f}", _clock(when, dated),
            str(row["comment"]).replace("_", " ").capitalize() or "Start"])
    return _Page(f"Waypoints: {flight.name}" if several else "Waypoints", table=table)


def _coverage(mission: Mission, swaths: Sequence[Any] | None, study_area: Any) -> _Page:
    lines = []
    for flight in mission:
        surveys = flight.plan[flight.plan["segment_type"] == "flight_line"]
        if len(surveys) == 0:
            lines.append(f"{flight.name}: no flight lines in the plan.")
            continue
        km = float(surveys["distance"].sum()) * 1.852
        minutes = float(surveys["time_to_segment"].sum())
        total = float(flight.plan["time_to_segment"].sum())
        lines.append(
            f"{flight.name}: {len(surveys)} flight lines, {km:,.0f} km, "
            f"{minutes:,.0f} min on line ({minutes / total:.0%} of the flight).")
    shapes = _parts(swaths if swaths is not None else ())
    if shapes:
        middle = _middle(shapes[0])
        covered = _equal_area(shapes, middle)
        lines.append(f"Sensor swaths cover {covered.area / 1e6:,.0f} km².")
        if study_area is not None:
            target = _equal_area(_parts([study_area]), middle)
            if not target.area > 0:
                raise HyPlanValueError("The study area has no area.  Check its corners.")
            share = covered.intersection(target).area / target.area
            lines.append(f"{share:.1%} of the study area is covered.")
    else:
        lines.append("Sensor swath coverage was not calculated.")
    return _Page("Coverage", lines=lines)


def _parts(shapes: Iterable[Any]) -> list[Any]:
    """Every single polygon, unrolled; they can be far apart."""
    return [
        _unrolled(part) for s in shapes if s is not None
        for part in shapely.get_parts(s) if not part.is_empty]


def _unrolled(shape: Any) -> Any:
    """The shape with longitudes that do not jump where it crosses 180 degrees."""
    def unroll(xy: Any) -> Any:
        # Whole turns only, so that rings still close exactly.
        turns = np.round((np.unwrap(xy[:, 0], period=360.0) - xy[:, 0]) / 360.0)
        return np.column_stack([xy[:, 0] + 360.0 * turns, xy[:, 1]])

    try:
        unrolled = shapely.transform(shape, unroll)
    except shapely.errors.GEOSException:  # it goes round a pole, so a ring no longer closes
        return shape
    return unrolled if unrolled.area > 0 else shape  # such as a box round the whole world


def _middle(shape: Any) -> float:
    return float(shape.bounds[0] + shape.bounds[2]) / 2.0


def _equal_area(shapes: Sequence[Any], middle: float) -> Any:
    """Union in an equal-area projection centered on the longitude *middle*."""
    near = [
        shapely.transform(s, lambda xy, turns=turns: xy - [middle + 360.0 * turns, 0.0])
        for s in shapes for turns in [round((_middle(s) - middle) / 360.0)]]
    # EPSG:6933, but it does not wrap longitudes beyond 180 degrees.
    return gpd.GeoSeries(near, crs="EPSG:4326").make_valid().to_crs(
        "+proj=cea +lat_ts=30 +datum=WGS84 +over").union_all()


def _checks(
    mission: Mission, issues: dict[str, list[PlanIssue]] | None, dated: bool,
) -> _Page:
    lines = []
    results = mission.check() if issues is None else issues
    for flight in mission:
        if flight.name not in results:
            lines.append(f"{flight.name}: not checked.")
            continue
        found = results[flight.name]
        lines += [f"{flight.name}: {issue.message}" for issue in found]
        if not found and issues is not None:
            lines.append(f"{flight.name}: no problems found in the checks supplied.")
        elif not found and flight.aircraft is not None:
            if flight.aircraft.endurance is None:
                lines.append(
                    f"{flight.name}: within its ceiling.  Endurance was not checked "
                    "because the aircraft has none set.")
            else:
                hours = flight.duration.m_as(ureg.hour)
                limit = flight.aircraft.endurance.m_as(ureg.hour)
                lines.append(
                    f"{flight.name}: within its ceiling and endurance "
                    f"({hours:.1f} of {limit:.1f} h).")
    if len(mission) > 1:
        close = mission.close_approaches()
        # The nearest ones, in time order.
        listed = sorted(
            sorted(close, key=lambda c: c.horizontal.m_as(ureg.nautical_mile))[:8],
            key=lambda c: c.start)
        for c in listed:
            when = f"{c.time:%Y-%m-%d %H:%M:%S}" if dated else f"{c.time:%H:%M:%S}"
            lines.append(
                f"{c.flights[0]} and {c.flights[1]} come within "
                f"{c.horizontal.m_as(ureg.nautical_mile):.1f} nmi and "
                f"{c.vertical.m_as(ureg.foot):,.0f} ft at {when} UTC.")
        if len(close) > 8:
            lines.append(
                f"{len(close) - 8} more close approaches, no nearer than these, are not listed.")
        if not close:
            lines.append("No two aircraft come within 5 nmi and 1,000 ft of each other.")
    if issues is None:
        lines.append("Not checked: terrain, airspace, weather and fuel.")
    else:
        lines.append("Terrain is covered only if it was part of the checks supplied.")
        lines.append("HyPlan does not check weather or fuel.  Airspace was not checked here.")
    lines.append("A planning aid.  The flight crew must make their own checks.")
    return _Page("Checks", lines=lines)
