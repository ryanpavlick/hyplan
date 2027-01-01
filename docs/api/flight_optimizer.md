# Flight Optimizer

Graph-based flight line ordering with endurance constraints, refueling
stops, and multi-day scheduling over a transit-time weighted directed
graph.  There are two methods, which return the same kind of result:

- {func}`~hyplan.flight_optimizer.greedy_optimize` flies to the nearest
  feasible line next, then shortens each flight with 2-opt and or-opt
  moves.  Fast, with no extra dependencies.
- {func}`~hyplan.flight_optimizer.optimize_route` searches the whole
  schedule with the OR-Tools routing solver, so it can also move lines
  between flights and days.  It takes a few seconds longer and usually finds
  shorter missions.  Pass `minimize="days"` to use as few days as it can.
  Needs `pip install hyplan[routing]`.

Leg times come from the same performance, wind and run-in / run-out model
as {func}`~hyplan.planning.compute_flight_plan`, so each sortie's estimate
matches the plan computed from it (gridded winds are approximated at a single
time).

## Graph construction

```{eval-rst}
.. autofunction:: hyplan.flight_optimizer.build_graph
```

## Optimization

```{eval-rst}
.. autofunction:: hyplan.flight_optimizer.greedy_optimize

.. autofunction:: hyplan.flight_optimizer.optimize_route
```

## Planning the sorties

```{eval-rst}
.. autofunction:: hyplan.flight_optimizer.plan_sorties

.. autoclass:: hyplan.flight_optimizer.Sortie
   :members:
```
