# Flight Box

Generate parallel, evenly-spaced flight lines covering a study area.

## Box generators

```{eval-rst}
.. autofunction:: hyplan.flight_box.box_around_center_line
.. autofunction:: hyplan.flight_box.box_around_polygon
.. autofunction:: hyplan.flight_box.box_around_polygon_terrain
.. autofunction:: hyplan.flight_box.box_around_center_terrain
```

## Choosing the fastest direction

The generators above use one direction: the long side of the smallest
rectangle around the polygon, unless you choose another.  `optimize_flight_box`
compares many directions by flight time, including turns, wind and transit.
It helps most for triangles and for concave areas such as U shapes.

```python
result = optimize_flight_box(aircraft, sensor, altitude, polygon, home)
plans = plan_sorties(aircraft, result.schedule)
print(result.candidates)  # time for each direction tried
```

It schedules the lines with `optimize_route` if OR-Tools is installed
(`pip install hyplan[routing]`), and with `greedy_optimize` otherwise.  OR-Tools
takes up to `time_limit` seconds for each direction scheduled (three or four by
default).  It is worth having when the survey needs refueling or several days.
For a quick answer, pass `optimizer=greedy_optimize`.

It assumes flat ground at `ground_elevation`, and a swath centered on the
track, so it can't be used with side-looking radars.

```{eval-rst}
.. autofunction:: hyplan.coverage.optimize_flight_box

.. autoclass:: hyplan.coverage.FlightBoxResult
   :members:
```

## Altitude helpers

```{eval-rst}
.. autofunction:: hyplan.flight_box.altitude_msl_for_pixel_size
```
