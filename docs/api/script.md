# Flight scripts

A `FlightScript` is a flight written as steps, with named places, variables,
loops and conditions. It is what the [notebook planner](planner.md) edits and
what [Goddard files](lait.md) are read into.

```python
import datetime
from hyplan import Airport, FlightScript, Place
from hyplan.aircraft import NASA_ER2

script = FlightScript(
    name="Ladder",
    start=Airport("KEDW"), finish=Airport("KEDW"),
    takeoff_time=datetime.datetime(2027, 6, 15, 16, tzinfo=datetime.timezone.utc),
    places={"A": Place(36.0, -119.5)},
    steps=[
        {"do": "set", "variable": "LEG", "value": 60},
        {"do": "line", "from": "A", "to": "=offset(A, LEG, 90)", "altitude_ft": 60_000},
    ],
)
plan = script.plan(NASA_ER2())
script.save("ladder.json")
```

`hyplan.script.STEP_KINDS` lists every step and its settings.

- In a script of only waypoints, lines and patterns, each waypoint is crossed on
  its heading. Once there is any other step, apart from a note, waypoints are
  flown to one after the other and their headings are not used.
- `land` with an airport code lands at that airport. With any other place within
  15 km of the departure airport, it returns to the departure airport.
- The rate given to `defaults` is for cruise climbs. `climb` and `descend` use
  the aircraft's own rate unless the step has one.
- `set_place` moves one place. Places worked out from it stay where they were.
- In expressions, `!`, `&&` and `||` work as in C: `!A == 1` means `(!A) == 1`.

```{eval-rst}
.. autoclass:: hyplan.script.FlightScript
   :members:
.. autoclass:: hyplan.script.Place
   :members:
.. autoclass:: hyplan.script.ScriptRun
   :members:
```
