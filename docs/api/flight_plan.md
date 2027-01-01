# Flight Plan

Assemble flight lines and waypoints into a complete mission plan with
segment-level timing, distances, and altitude profiles.

## Plan computation

```{eval-rst}
.. autofunction:: hyplan.planning.compute_flight_plan
```

## Validation

```{eval-rst}
.. autofunction:: hyplan.planning.validate_flight_plan

.. autoclass:: hyplan.planning.PlanIssue
   :members:
```

## Record builders

```{eval-rst}
.. autofunction:: hyplan.planning.create_flight_line_record
.. autofunction:: hyplan.planning.process_flight_phase
```
