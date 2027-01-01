# Exports

Export flight plans to various pilot, archival, and briefing formats.

## Functions

```{eval-rst}
.. autofunction:: hyplan.exports.to_excel
.. autofunction:: hyplan.exports.to_pilot_excel
.. autofunction:: hyplan.exports.to_kml
.. autofunction:: hyplan.exports.to_gpx
.. autofunction:: hyplan.exports.to_foreflight_csv
.. autofunction:: hyplan.exports.to_honeywell_fms
.. autofunction:: hyplan.exports.to_er2_csv
.. autofunction:: hyplan.exports.to_icartt
.. autofunction:: hyplan.exports.to_txt
.. autofunction:: hyplan.exports.to_trackair
```

## Briefings

`to_pptx` and `to_docx` write a summary, map, altitude and sun plots,
waypoint tables, coverage and checks. They need the `briefing` extra
(`pip install hyplan[briefing]`), and `cartopy` for coastlines on the map.

The checks page says what was not checked. Terrain is only included if you
run that check yourself and pass the result:

```python
issues = mission.check(check_terrain=True)
to_pptx(mission, "briefing.pptx", issues=issues)
```

```{eval-rst}
.. autofunction:: hyplan.exports.to_pptx
.. autofunction:: hyplan.exports.to_docx
```
