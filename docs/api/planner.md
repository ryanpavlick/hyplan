# Notebook planner

`Planner` is a flight planner that runs inside a notebook. The map, table and
plots stay in step, and later cells can use the plan.

```python
import hyplan

planner = hyplan.Planner()          # or Planner("survey.json")
planner
```

```python
planner.mission["High"].plan        # the flight plan, as from compute_flight_plan
planner.sequence("High")            # its flight lines and waypoints
planner.export("pptx", "foreflight", folder="files")
```

Install it with `pip install hyplan[planner]`. It works in JupyterLab, Jupyter
Notebook 7 and VS Code.

## What is where

| Panel | For |
|---|---|
| **Waypoints** | The table. Select points to move, rotate, reverse, snap to a track or change together. Paste rows, and choose columns such as headwind and sun. Terrain and airspace checks. |
| **Maneuvers** | The flight as steps: takeoff, climbs, turns, holds, flight lines and patterns. Drag to reorder. Variables, repeats, macros and named places. |
| **Survey** | Flight boxes, the order of lines, splitting over flights and days, and tools for flight lines. |
| **Layers** | Weather, map services, airspace, satellites, range rings, your own files, and the map projection. |
| **Flights** | Aircraft, wind, sensor and start of each flight. Meeting another flight, versions and marks. |
| **Export** | Files for pilots, other planners and briefings. |

Click the map first, and the mouse wheel zooms it; until then the wheel scrolls
the notebook. On the map, drag a point to move it. Shift adds to the selection, Shift and
drag selects an area, and arrow keys nudge what is selected. Delete removes it
and Ctrl+Z undoes.

## Flight boxes

Draw an area with the box tool, or give a size. HyPlan covers it with parallel
lines, spaced by a sensor's swath or by a distance. The box stays live: drag a
corner or change a setting and its lines are drawn again. Changes made to single
lines of a box are then lost, including pieces and copies of its lines.

- **Find the fastest heading** tries headings every 15°, along and across the
  area's long side, and the heading it has now. It keeps the one with the
  shortest flight.
- **Optimize order** uses {func}`~hyplan.flight_optimizer.optimize_route`, or
  `greedy_optimize` if OR-Tools is not installed. Steps inside a repeat or
  condition stay where they are.
- **Split into flights** divides the work over as many flights and days as it
  needs. A box whose lines end up in several flights becomes ordinary lines.

## Files

The planner saves its own `.json` file, which holds everything. Moving Lines
workbooks (`.xlsx`), Moving Lines patterns and Goddard flights (`.flt`) and
Goddard macros (`.mflt`) can be opened, and the Export panel writes workbooks
and `.flt` files. See [Moving Lines](moving_lines.md) and
[Goddard](lait.md) for what those files cannot hold.

A file's places and macros are added to those you have. One whose name is taken
gets a number, such as `A_2`, and the file's flights use the new name. The
aircraft comes from the file if it names one, and otherwise is the one you chose.
Flights whose names would give the same file name are exported with a number.

`planner.export` takes the kinds below. Like the **Export** panel, it writes
one file for the whole plan or one for each flight.

| Kind | File | One for |
|---|---|---|
| `pptx` | PowerPoint briefing (`.pptx`) | the plan |
| `docx` | Word briefing (`.docx`) | the plan |
| `moving_lines` | Moving Lines workbook (`.xlsx`) | the plan |
| `kml` | Google Earth, with places and marks (`.kml`) | the plan |
| `summary` | Table of flights (`.csv`) | the plan |
| `pilot` | Pilot waypoint sheet (`.xlsx`) | each flight |
| `foreflight` | ForeFlight (`.csv`) | each flight |
| `honeywell` | Honeywell FMS (`.csv`) | each flight |
| `er2` | ER-2 waypoints (`.csv`) | each flight |
| `gpx` | GPX (`.gpx`) | each flight |
| `icartt` | ICARTT track (`.ict`) | each flight |
| `text` | Text (`.txt`) | each flight |
| `trackair` | TrackAir (`.txt`) | each flight |
| `goddard` | Goddard flight planner (`.flt`) | each flight |
| `geojson` | GeoJSON (`.geojson`) | each flight |

If Goddard's planner does not have the flight's aircraft, name one it has:
`planner.export("goddard", goddard_aircraft="DC-8")`. Saving from the panel does
not replace files that are already in the folder unless you agree;
`planner.export` replaces them.

## Pasted rows

**Paste rows** and places **from a list** take one point per line: name,
latitude, longitude, altitude. The name can be left out.

- Separate cells with commas, tabs, semicolons or spaces. `36 30 N 119 12 W`
  works too.
- Altitudes are feet. `10000`, `5000 ft`, `3000 m` and `FL250` are read. A number
  such as `10,000` needs quotes in a row with commas.
- If the points are numbered, put a heading row such as
  `name, latitude, longitude` first. Otherwise a row such as `1, 36.5, -119.2`
  is refused, as the 1 could be a latitude.

## Expressions

Any setting of a maneuver can be an expression that starts with `=`:

- variables set by an earlier step, as in `=LEG / 2`
- `altitude_ft`, `heading`, `minutes` and `here`, for where the aircraft is
- positions: `offset(A, 60, 90)` is 60 nmi east of place A

Expressions are read by HyPlan and cannot run Python code.

## Weather

**Get wind forecast** downloads GFS, GEOS-FP or MERRA-2 winds around a flight.
A forecast covers the area and hours of that flight only, so it has the flight's
name. Getting it again replaces it.
Your own data can be added from a cell, as an `xarray` dataset, a HyPlan wind
field, or a function of time, altitude in feet, latitudes and longitudes:

```python
planner.add_weather("model", xarray.open_dataset("ozone.nc"))
planner.add_layer("weather", source="model", field="O3")
```

The data must be on a latitude and longitude grid, so regrid projected data such
as HRRR or WRF first. Levels can be pressures, or altitudes in meters or feet. Of
other dimensions, such as ensemble members, the first entry is used; choose
another with `.isel()`.

Maps follow the time slider and the aircraft's height unless you fix them. The
**Weather slice** plot shows the same data under the flight.

Web map services are added by address. NASA GIBS, and forecast servers that
speak WMS, work this way, including Mission Support System servers with
vertical sections.

Turned pictures in KML files are not drawn, and the layer names them. Use a
GeoTIFF instead.

## What needs something extra

- World airspace needs a free [OpenAIP](https://www.openaip.net) key in
  `OPENAIP_API_KEY`.
- All three forecast downloads (GFS, GEOS-FP and MERRA-2) need
  `pip install hyplan[winds]`. MERRA-2 also needs a NASA Earthdata login.
- Magnetic directions need `pip install hyplan[mag]`.
- Airspace, satellites, ocean tracks, forecasts and satellite pictures need the
  internet. Land and borders do not.
- Layers from other people's services are not for navigation.

## Not included

Fuel is not planned. The planner shows one map at a time.

```{eval-rst}
.. autoclass:: hyplan.planner.widget.Planner
   :members: mission, flight, sequence, save, export, undo, add_weather, add_layer
```
