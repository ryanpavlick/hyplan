# Goddard Flight Planner files

Read and write the `.flt` files of Leslie Lait's Goddard Flight Planner.

```python
from hyplan import initialize_data, read_lait, to_lait
from hyplan.aircraft import NASA_ER2

initialize_data()
aircraft = NASA_ER2()

flight = read_lait("demo_er2_01_0.flt")
plan = flight.build(aircraft).plan()

to_lait(plan, "revised.flt", aircraft, flight.takeoff_time, "revised")
```

## Reading

A `.flt` file lists maneuvers rather than a track, so `build()` flies them
again with [FlightBuilder](maneuvers.md). HyPlan's aircraft model sets the
speeds, climb rates and turn radii, so times differ from the original planner.
`build()` returns the builder, so you can add more maneuvers before `plan()`.

- **Macros** (`.mflt`) have no starting point. Add one to a flight that has
  been built:

  ```python
  builder = flight.build(aircraft)
  macro = read_lait("butterfly.mflt")
  plan = macro.build(aircraft, builder=builder).plan()
  ```

- **Departure airport**: the nearest one to the file's starting point. Pass
  `airport=` if HyPlan does not have it.
- **Cruise climbs** need a rate. Only the ER-2 has a default; for others pass
  `cruise_climb_rate=`, or the legs are flown level with a warning.
- **Climbs as high as possible** (`ascend_toloc`, `asc_toloc`) stop at the
  aircraft's service ceiling.
- **Approximated maneuvers** are logged as warnings, as are speeds, rates, radii
  and turn sides that HyPlan does not use for a maneuver.
- **Usual settings** (`set_parm_defs`) apply to the maneuvers listed after them.
  In a repeat or a condition this may differ from the order flown, so it is
  logged.
- **Loops, conditions and variables** work: `repeat`, `for`, `while`, `if` and
  `goto`.
- Fuel and aircraft settings in the file are ignored.

## Writing

`to_lait` needs an aircraft that the original planner has. For any other, pass
the name of the closest one, for example `"Gulfstream V"`.

`to_lait` writes either a [script](script.md) or a plan. A script keeps its
repeats, variables and places, but:

- Place names become capitals, digits and underscores, so `Mono Lake` is
  written as `MONO_LAKE`. Airports used as places are added to the file.
- His planner has separate maneuvers for climbing and descending to a place. To
  tell which one a leg is, HyPlan flies the script. It raises an error if the
  leg climbs on one pass of a repeat and descends on another, or if a macro with
  such a leg has no starting point. Write the plan instead, or give the macro a
  `start`.
- Steps that his planner lacks raise an error. Write the plan instead.

In a plan, flight lines become ordinary legs, and wind is not written. Where flight lines
are closer together than a turn, the turn between them is written as arcs.

The files follow the format in the planner's source code. They have been read
back with HyPlan but not opened in the planner itself, which needs IDL.

## Functions

```{eval-rst}
.. autofunction:: hyplan.lait.read_lait
.. autofunction:: hyplan.lait.to_lait
.. autoclass:: hyplan.lait.LaitFlight
   :members:
```
