# Maneuvers

Build a flight by saying what the aircraft does next. `FlightBuilder` tracks
its position, heading and altitude and works out the waypoints.

```python
from hyplan import Airport, FlightBuilder, initialize_data, ureg
from hyplan.aircraft import NASA_ER2

initialize_data()

flight = FlightBuilder(NASA_ER2(), Airport("KEDW"))
flight.takeoff(60_000 * ureg.feet, heading=235)
flight.cruise_climb_to((24.6, -125.2))
flight.spiral(45_000 * ureg.feet)
flight.climb(62_000 * ureg.feet)

# A lawnmower pattern: 200 km legs, 50 km apart.  The spacing is the 20 km
# leg between them plus two turn radii of 15 km.
flight.turn_to(0)
radius = 15 * ureg.km
for side in (90, -90, 90):
    flight.fly(distance=200 * ureg.km).turn(side, radius=radius)
    flight.fly(distance=20 * ureg.km).turn(side, radius=radius)

plan = flight.land().plan()
```

Positive turns are to the right. Existing flight lines and patterns can be
flown with `add()`. If a maneuver is impossible, such as a climb above the
service ceiling or faster than the aircraft's own, it raises an error and
leaves the flight as it was.  `follow()` is more lenient, because published
procedures have short steep legs: see its description below.

Give any wind to `FlightBuilder`, not to `plan()`, because it affects where
climbs and timed legs end. The aircraft is assumed to hold its ground track, so
turns stay circular over the ground. HyPlan does not check the extra bank this
takes: a 100 kt wind raises the ER-2's from 20 to about 30 degrees in the
tightest turn, so use a larger `radius` in strong wind.

## Cruise climb

Aircraft such as the ER-2 drift upward in cruise as they burn fuel. HyPlan
models this as a constant climb rate, `Aircraft.cruise_climb_rate`, up to the
service ceiling; it does not model fuel or weight. Only the ER-2 has a default
rate. For other aircraft pass `rate=`.

The ER-2 rate, 280 ft/h, is the median of the 76 flights that climbed, out of
129 in the 2013–2026 flight logs examined. The other flights mostly held one
altitude, so use `fly_to` if you expect to be assigned a fixed level.

Without the builder, give a waypoint `segment_type="cruise_climb"` and the leg
that departs from it climbs evenly to the next waypoint's altitude. If the leg
is too short for the aircraft to climb or descend that far, HyPlan logs a
warning and uses the time the aircraft needs.

```{eval-rst}
.. autoclass:: hyplan.maneuvers.FlightBuilder
   :members:
```
