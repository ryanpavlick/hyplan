# Moving Lines files

Exchange flights with
[Moving Lines](https://github.com/samuelleblanc/fp), an interactive planner
that keeps each flight in an Excel sheet.

```python
from hyplan import compute_flight_plan, read_moving_lines
from hyplan.exports import to_excel

to_excel(plan, "flight.xlsx", aircraft=er2, takeoff_time=takeoff, mission_name="Survey")
# ... edit in Moving Lines and save ...
(flight,) = read_moving_lines("flight.xlsx")
revised = compute_flight_plan(er2, flight.waypoints, takeoff_time=flight.takeoff_time)
```

Reading needs `openpyxl`.

What does not survive the round trip:

- **Flight lines** come back as waypoints, so their legs are transits. Sensor
  and swath settings are not in the file.
- **Headings** are worked out from the legs, so turns can differ a little.
- **Times** are recalculated. The top of a climb is an ordinary waypoint in the
  file, and a small change in climb performance or wind can make HyPlan add a
  climbing circle before it, which takes several minutes.
- **Waypoint names** are replaced by generated ones such as `H1501`: H, the day
  of the month, and the waypoint's number. From the 101st waypoint on they have
  six characters, one more than Moving Lines' own. A hold uses up a number, so
  the one after it is missing.
- **Polygon names** are replaced by `pg01`, `pg02` and so on.
- **A missing takeoff time** is written as 00:00 UTC on today's date.
- **Altitudes below sea level** are read as 0, with a warning.

The files follow the layout in Moving Lines' source code. They have not been
tested with the program itself.

`read_moving_lines_annotations` reads the points and areas marked on the map,
and `read_moving_lines_pattern` reads the `.flt` pattern files of its "flight
modules" (they share an ending with Goddard flights, but are a different format).
A mark without a time has an empty `CumLegT` cell.

```{eval-rst}
.. autofunction:: hyplan.moving_lines.read_moving_lines
.. autoclass:: hyplan.moving_lines.MovingLinesFlight
   :members:
.. autofunction:: hyplan.moving_lines.read_moving_lines_annotations
.. autofunction:: hyplan.moving_lines.read_moving_lines_pattern
```
