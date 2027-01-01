# Missions

Several aircraft flying at once, on a shared UTC clock.

```python
import datetime
from hyplan import Mission, ureg

takeoff = datetime.datetime(2027, 6, 15, 16, 0)
mission = Mission("Joint survey")
mission.add("High", er2, high_lines, takeoff, takeoff_airport=kedw, return_airport=kedw)
mission.add("Low", p3, low_lines, takeoff, takeoff_airport=kpmd, return_airport=kpmd)

# Move the P-3's takeoff so it arrives 2 minutes after the ER-2.
mission.meet("Low", "High", at=(36.2, -119.0), lag=2 * ureg.minute)

mission.position_at(datetime.datetime(2027, 6, 15, 17, 0))
mission.close_approaches()
mission.to_excel("joint.xlsx")  # one Moving Lines sheet per flight
```

`meet` and `arrive_at` only move takeoff times. Both flights must already pass
the meeting place, and the first pass is used. If a flight goes by several
times before it leaves the area, that is the first time it is about as near as
it gets. A flight added with a
`wind_source` is replanned for the new takeoff time.

Positions follow the plan at a steady speed within each segment, and altitude
changes evenly within a segment. Close approaches during climbs, descents and
turns are therefore approximate.

Holds and spiral climbs or descents are flown as whole turns of their orbit.
Where on the orbit the aircraft will be at a given time is not known, so
`close_approaches` counts the whole orbit, while `position_at`, `track` and
`separation` give one possible position. Every row of a plan passed to
`add_plan` needs a time, positions and altitudes.

This is a planning aid and does not replace
deconfliction by the flight crews.

```{eval-rst}
.. autoclass:: hyplan.mission.Mission
   :members:
.. autoclass:: hyplan.mission.MissionFlight
   :members:
.. autoclass:: hyplan.mission.CloseApproach
   :members:
```
