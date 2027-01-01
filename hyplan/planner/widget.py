"""The flight planner that runs inside a notebook."""

from __future__ import annotations

import base64
import copy
import datetime
import inspect
import json
import logging
import math
from collections.abc import Callable, Mapping
from importlib.resources import files as package_files
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..airports import initialize_data
from ..exceptions import HyPlanError, HyPlanValueError
from ..lait import _LAIT_AIRCRAFT
from ..mission import Mission
from ..planning import validate_flight_plan
from ..script import STEP_KINDS, FlightScript
from ..units import ureg
from . import layers as _layers
from .document import COLORS, PlannerDocument, aircraft_names, new_id, unique, utc
from .edits import PATTERN_FORMS, Edits, pattern_settings
from .files import EXPORTS, export, open_file, zipped
from .survey import BOX_DEFAULTS
from .terrain import CREDIT, elevations
from .weather import WeatherData, weather_data

try:
    import anywidget
    import traitlets
except ImportError as e:  # pragma: no cover
    raise ImportError("The planner needs anywidget: pip install hyplan[planner]") from e

if TYPE_CHECKING:
    from ..aircraft import Aircraft

logger = logging.getLogger(__name__)

__all__ = ["Planner"]

#: Questions that change nothing.
_QUESTIONS = ("find", "find_passes", "line_report", "box_report")
_INTERNAL = {"box", *_QUESTIONS}
EDIT_NAMES = frozenset(
    name for name, _ in inspect.getmembers(Edits, inspect.isfunction)
    if not name.startswith("_") and name not in _INTERNAL)
_FORECASTS = {"NOAA GFS forecast": "gfs", "NASA GEOS-FP": "gmao", "NASA MERRA-2 (past dates)": "merra2"}
_EXPORT_OPTIONS = {"pi_name", "institution", "coord_format", "magnetic", "sections", "goddard_aircraft"}


def _static(name: str) -> str:
    return package_files("hyplan.planner").joinpath(f"static/{name}").read_text(encoding="utf-8")


def _script() -> str:
    wrap = ("const proj4=(function(){const module={exports:{}},exports=module.exports;\n"
            f"{_static('proj4.js')}\nreturn module.exports;}})();\n")
    # The page adds its own styles, so that they also arrive inside a shadow root.
    styles = f"const STYLES={json.dumps(_static('ol.css') + _static('planner.css'))};\n"
    return f"{_static('ol.js')}\n{wrap}{styles}{_static('planner.js')}"


class Planner(anywidget.AnyWidget):
    """Plan flights on a map in a notebook.

    Display it in a cell, edit on the map or in the tables, and use the result
    in later cells::

        planner = hyplan.Planner("survey.json")
        planner
        planner.mission["High"].plan

    Args:
        source: A planner file, a Moving Lines workbook or a Goddard flight to
            open; or a :class:`~hyplan.mission.Mission`, a
            :class:`~hyplan.script.FlightScript`, or a list of scripts.
            Nothing starts an empty plan.
        aircraft: Your own aircraft, by the name to show.  For a mission or a
            file that does not say, the first one flies it.
        winds: Wind fields, by the name to show.  They can be used to plan and
            be drawn on the map.
        name: Name of a new plan.
        height: Height of the map in pixels.

    The document is saved as HyPlan's own ``.json`` file.  Moving Lines
    workbooks and Goddard files can be imported and exported.
    """

    height = traitlets.Int(540).tag(sync=True)

    def __init__(
        self,
        source: Any = None,
        *,
        aircraft: Mapping[str, Aircraft] | Aircraft | None = None,
        winds: Mapping[str, Any] | None = None,
        name: str | None = None,
        height: int = 540,
    ):
        if aircraft is not None and not isinstance(aircraft, Mapping):
            aircraft = {str(getattr(aircraft, "aircraft_type", None) or "My aircraft"): aircraft}
        self.document = PlannerDocument(aircraft=aircraft, winds=winds)
        self.path: Path | None = None
        """Where Save writes."""
        self._edits = Edits(self.document)
        self._weather: dict[str, WeatherData] = {}
        self._stamps: dict[str, int] = {}
        for label, wind in self.document.winds.items():
            self._keep_weather(label, weather_data(wind))
        self._forecasts: dict[tuple[str, str, str], str] = {}
        """Name of the forecast got for each flight id, source and day."""
        self._sent: dict[str, tuple[Any, ...]] = {}
        try:
            initialize_data()
        except Exception as e:
            logger.warning("Airports are not available: %s", e)
        self._extra_checks: list[dict[str, str]] = []
        self._checked_revs: dict[str, int] = {}
        self._hidden: dict[str, dict[str, Any]] = {}
        if source is not None:
            self._load(source, next(iter(aircraft), None) if aircraft else None)
        if name:
            self.document.data["name"] = name
        # Only now, so that a missing file is reported before the page is built.
        self._esm = _script()
        super().__init__(height=height)
        self.on_msg(self._receive)

    # -- from Python ---------------------------------------------------

    def _load(self, source: Any, aircraft: str | None) -> None:
        doc = self.document
        if isinstance(source, (str, Path)):
            path = Path(source).expanduser()
            result = open_file(doc, path.name, path.read_bytes(), aircraft)
            if "pattern" in result:
                raise HyPlanValueError(
                    "This is a pattern, not a flight. Open it from the planner's Pattern menu.")
            if result.get("replaced"):
                self.path = path
            elif doc.data["name"] == "Untitled":
                doc.data["name"] = path.stem
        elif isinstance(source, Mission):
            self._load_mission(source)
        elif isinstance(source, (FlightScript, list, tuple)):
            for script in [source] if isinstance(source, FlightScript) else source:
                if not isinstance(script, FlightScript):
                    raise HyPlanValueError(
                        "Give FlightScript objects, or FlightScript.from_sequence(...) for flight lines.")
                doc.add_flight(script, aircraft or "NASA_ER2")
        else:
            raise HyPlanValueError(f"The planner cannot open a {type(source).__name__}.")

    def _load_mission(self, mission: Mission) -> None:
        doc = self.document
        doc.data["name"] = mission.name or "Untitled"
        for flight in mission:
            if flight._sequence is None or flight.aircraft is None:
                raise HyPlanValueError(
                    f"{flight.name} was added as a finished plan, so its points cannot be edited. "
                    "Add it with Mission.add().")
            settings = flight._plan_kwargs
            known = next((n for n in aircraft_names()
                          if type(flight.aircraft) is type(doc.aircraft(n))
                          and vars(flight.aircraft) == vars(doc.aircraft(n))), None)
            if known is None:
                known = next((k for k, a in doc.own_aircraft.items() if a is flight.aircraft), None)
            if known is None:
                known = unique(str(getattr(flight.aircraft, "aircraft_type", "") or "Aircraft"),
                               [*doc.own_aircraft, *aircraft_names()])
                doc.own_aircraft[known] = flight.aircraft
            wind: dict[str, Any] = {"kind": "still"}
            if settings.get("wind_source") is not None:
                label = unique(f"{flight.name} wind", doc.winds)
                doc.winds[label] = settings["wind_source"]
                self._keep_weather(label, weather_data(settings["wind_source"]))
                wind = {"kind": "source", "source": label}
            elif settings.get("wind_speed") is not None:
                wind = {"kind": "constant", "speed_kt": settings["wind_speed"].m_as(ureg.knot),
                        "from_deg": float(settings.get("wind_direction") or 0.0)}
            doc.add_flight(FlightScript.from_sequence(
                flight._sequence, flight.name, start=settings.get("takeoff_airport"),
                finish=settings.get("return_airport"), takeoff_time=flight.takeoff_time), known, wind=wind)

    @property
    def mission(self) -> Mission:
        """All flights as planned now."""
        return self.document.mission()

    def flight(self, name: str | None = None) -> FlightScript:
        """One flight as a script; the first by default."""
        if not self.document.flights:
            raise HyPlanValueError("There are no flights yet.")
        return self.document.script(self.document.flight(name or self.document.flights[0]["id"]))

    def sequence(self, name: str | None = None) -> list[Any]:
        """One flight as flight lines, waypoints and patterns, for other HyPlan functions."""
        if not self.document.flights:
            raise HyPlanValueError("There are no flights yet.")
        flown = self.document.flown(name or self.document.flights[0]["id"])
        if flown.run is None or flown.problem:
            raise HyPlanValueError(flown.problem or "Nothing to fly.")
        return list(flown.run.sequence)

    def save(self, filepath: str | Path | None = None) -> Path:
        """Write the plan, by default where it was opened or last saved."""
        path = Path(filepath).expanduser() if filepath else self.path
        if path is None:
            raise HyPlanValueError('Give a name, such as planner.save("survey.json").')
        if path.suffix.lower() != ".json":
            path = path.with_name(path.name + ".json")
        self.document.save(path)
        self.path = path
        self._send_state()
        return path

    def export(
        self, *kinds: str, folder: str | Path = ".", flights: list[str] | None = None, **options: Any,
    ) -> list[Path]:
        """Write files for others, such as ``planner.export("pptx", "foreflight")``.

        Args:
            *kinds: Any of the kinds listed on the planner's page of the
                documentation, which are the keys of
                ``hyplan.planner.files.EXPORTS``.
            folder: Where to write them.  Files already there are replaced.
            flights: Names of the flights; all by default.
            **options: ``pi_name``, ``institution``, ``coord_format``,
                ``magnetic``, ``sections``, and ``goddard_aircraft``: the name
                Goddard's planner has for the aircraft, needed for
                ``"goddard"`` when it does not have the flight's own.
        """
        if unknown := sorted(set(options) - _EXPORT_OPTIONS):
            raise HyPlanValueError(
                f"Export has no option {', '.join(unknown)}; "
                f"it has {', '.join(sorted(_EXPORT_OPTIONS))}.")
        chosen = [self.document.flight(f)["id"] for f in flights] if flights is not None else None
        made = export(self.document, list(kinds), chosen, options)
        Path(folder).mkdir(parents=True, exist_ok=True)
        out = []
        for name, data in made.items():
            path = Path(folder) / name
            path.write_bytes(data)
            out.append(path)
        return out

    def undo(self) -> None:
        """Take back the last change."""
        self.document.undo()
        self._send_state()

    def add_weather(self, name: str, source: Any, *, units: str = "", label: str = "value") -> None:
        """Make data available as a map layer.

        Args:
            name: Name to show.
            source: A wind field, an xarray Dataset, a netCDF file, or a
                function of time, altitude in feet, latitudes and longitudes.
            units: Units of a function's values.
            label: What a function's values are.
        """
        self._keep_weather(name, weather_data(source, label, units))
        if hasattr(source, "wind_at"):
            self.document.winds[name] = source
        self._send_state(weather=True)

    def _keep_weather(self, name: str, data: WeatherData) -> None:
        """Hold weather under a name; its stamp makes the page draw layers of it again."""
        self._weather[name] = data
        self._stamps[name] = self._stamps.get(name, 0) + 1

    def add_layer(self, kind: str, name: str | None = None, **settings: Any) -> None:
        """Add a map layer.

        Args:
            kind: One of :data:`~hyplan.planner.layers.LAYER_KINDS`.
            name: Name to show.
            **settings: Settings of that kind.
        """
        for key, value in settings.items():
            if key == "file" and isinstance(value, (str, Path)):
                settings["file"] = {"name": Path(value).name,
                                    "data": base64.b64encode(Path(value).read_bytes()).decode()}
        self.document.edit(lambda: self._add_layer(kind, settings, name))
        self._send_state()

    # -- the browser ---------------------------------------------------

    def _receive(self, _: Any, message: Any, buffers: Any) -> None:
        """Answer one request from the page."""
        if not isinstance(message, dict):
            return
        number, op = message.get("id"), str(message.get("op"))
        args = message.get("args") or {}
        try:
            action: Callable[..., dict[str, Any] | None] | None = getattr(self, f"_on_{op}", None)
            if action is not None:
                reply = action(**args)
                if reply is not None:
                    self.send({"kind": "reply", "id": number, **reply})
                return
            if op in _QUESTIONS:
                self.send({"kind": "reply", "id": number, "answer": getattr(self._edits, op)(**args)})
                return
            if op not in EDIT_NAMES:
                raise HyPlanValueError(f"Unknown request {op!r}.")
            done = bool(message.get("done", True))
            put_back = self._snapshot()
            result = self.document.edit(lambda: getattr(self._edits, op)(**args), done)
            try:
                self._send_state(number, result if isinstance(result, dict) else {}, done)
            except Exception:
                put_back()
                raise
        except HyPlanError as e:
            self._refuse(number, str(e))
        except Exception as e:
            logger.exception("The planner could not do %s", op)
            self._refuse(number, f"This did not work. {type(e).__name__}: {e}")

    def _refuse(self, number: Any, problem: str) -> None:
        """Report a problem; the page waits for an answer whatever happens."""
        try:
            self._send_state(number, problem=problem)
        except Exception:
            logger.exception("The planner could not send its state")
            self.send({"kind": "reply", "id": number, "problem": problem})

    def _snapshot(self) -> Callable[[], None]:
        """Remember the document; the result puts it back as it was."""
        doc, path = self.document, self.path
        data, before, changed = copy.deepcopy(doc.data), doc._before, doc.changed
        undo, redo = list(doc.undo_stack), list(doc.redo_stack)

        def put_back() -> None:
            doc.data, doc._before, doc.changed, self.path = data, before, changed, path
            doc.undo_stack[:], doc.redo_stack[:] = undo, redo
        return put_back

    def _light(self) -> dict[str, Any]:
        """The document without the contents of files, which the page does not need."""
        data = dict(self.document.data)
        data["macros"] = {k: len(v) for k, v in data["macros"].items()}
        data["flights"] = [
            {**f, "versions": [{k: v for k, v in old.items() if k in ("id", "name", "text", "saved")}
                               for old in f["versions"]]} for f in data["flights"]]
        light = []
        for layer in data["layers"]:
            settings = {k: {"name": v.get("name")} if isinstance(v, dict) and "data" in v else v
                        for k, v in layer["settings"].items() if k != "times"}
            # The page draws a layer again when its stamp changes.  Neither a new file of the
            # same name nor new weather of the same name shows in the settings.
            files = [v["data"] for v in layer["settings"].values() if isinstance(v, dict) and "data" in v]
            stamp = [hash(f) % 2**32 for f in files] or self._stamps.get(layer["settings"].get("source"), 0)
            light.append({**layer, "settings": settings, "stamp": stamp})
        data["layers"] = light
        return data

    def _send_state(
        self, number: Any = None, result: dict[str, Any] | None = None, done: bool = True,
        problem: str = "", everything: bool = False, weather: bool = False,
    ) -> None:
        doc = self.document
        # The page forgets a flight that is gone, so send all of it if undo brings it back.
        here = {f["id"] for f in doc.flights}
        sent = {} if everything else {k: v for k, v in self._sent.items() if k in here}
        flights = []
        for flight in doc.flights:
            flown, good = doc.flown(flight["id"]), doc.last_good(flight["id"])
            # While dragging, the sun and the checks wait for the end.
            key = (flown.rev, good.rev if good else 0, flight["name"], flight["finish"], done)
            old = sent.get(flight["id"])
            if old == key or (old is not None and not done and old[:-1] == key[:-1]):
                continue
            sent[flight["id"]] = key
            flights.append(doc.describe_flight(flight["id"], sun=done))
        message: dict[str, Any] = {
            "kind": "state", "id": number, "doc": self._light(), "flights": flights,
            "positions": {n: [round(a, 6), round(b, 6)] for n, (a, b) in doc.positions().items()},
            "patterns": self._patterns(), "can_undo": bool(doc.undo_stack),
            "can_redo": bool(doc.redo_stack), "changed": doc.changed,
            "file": self.path.name if self.path else "", "problem": problem,
            "result": result or {}, "done": done}
        if done:
            if self._extra_checks and self._checked_revs != self._revs():
                self._extra_checks = []
            message["checks"] = [*doc.checks(), *self._extra_checks]
        if everything or weather:
            message["weather"] = self._weather_list()
            message["winds"] = list(doc.winds)
        self.send(message)
        self._sent = sent  # only now, in case something above failed

    def _revs(self) -> dict[str, int]:
        """A number for each flight that changes when its route, heights or times may have."""
        return {f["id"]: self.document.flown(f["id"]).rev for f in self.document.flights}

    def _patterns(self) -> dict[str, Any]:
        """Settings of each pattern step, in the planner's units."""
        out = {}
        for flight in self.document.flights:
            for i, step in enumerate(flight["steps"]):
                if step.get("do") == "pattern":
                    pattern = step["pattern"]
                    kind = str(pattern.get("kind"))
                    out[f"{flight['id']}:{i}"] = {
                        "kind": kind, "name": pattern.get("name") or "",
                        "settings": pattern_settings(kind, pattern.get("params", {}))
                        if kind in PATTERN_FORMS else None}
        return out

    def _weather_list(self) -> dict[str, Any]:
        return {name: {"fields": data.fields, "wind": data.has_wind,
                       "times": [t.isoformat() for t in data.times] if data.times else None}
                for name, data in self._weather.items()}

    def _on_hello(self) -> dict[str, Any]:
        """Everything a page needs when it opens."""
        kinds = {
            do: {"label": kind.label, "group": kind.group, "settings": [
                {"key": s.key, "label": s.label, "kind": s.kind, "required": s.required,
                 "choices": list(s.choices), "help": s.help} for s in kind.settings]}
            for do, kind in STEP_KINDS.items()}
        layer_kinds = {
            key: {"label": k.label, "group": k.group, "needs": list(k.needs), "help": k.help,
                  "settings": [{**s, "choices": list(s.get("choices", ()))} for s in k.settings]}
            for key, k in _layers.LAYER_KINDS.items()}
        patterns = {
            key: {"label": label, "settings": [
                {"key": k, "label": text, "kind": unit, "default": default}
                for k, text, unit, default in form]}
            for key, (label, form) in PATTERN_FORMS.items()}
        self._send_state(everything=True)
        return {"catalog": {
            "steps": kinds, "layers": layer_kinds, "patterns": patterns,
            "aircraft": {**{n: n for n in self.document.own_aircraft}, **aircraft_names()},
            "sensors": _layers.sensor_names(), "satellites": _layers._satellite_names(),
            "exports": {k: {"label": v[0], "ending": v[1], "together": v[2]} for k, v in EXPORTS.items()},
            "services": _layers.SERVICES, "forecasts": list(_FORECASTS), "box": BOX_DEFAULTS,
            "colors": list(COLORS), "credit": CREDIT, "goddard_aircraft": [a[0] for a in _LAIT_AIRCRAFT]}, "land": _layers.land()}

    def _on_undo(self) -> dict[str, Any]:
        self.document.undo()
        return self._done({})

    def _on_redo(self) -> dict[str, Any]:
        self.document.redo()
        return self._done({})

    def _on_finish(self) -> dict[str, Any]:
        self.document.finish()
        return self._done({})

    def _on_set_view(self, values: dict[str, Any]) -> dict[str, Any]:
        """Keep how the page is arranged with the plan; not something to undo."""
        self.document.data["view"] = {**self.document.data["view"], **values}
        return {}

    # files

    def _on_open(self, name: str, data: str = "", path: str = "", aircraft: str | None = None) -> dict[str, Any] | None:
        """Open a file from the page, or from the computer HyPlan runs on."""
        if path:
            source = Path(path).expanduser()
            if not source.is_file():
                raise HyPlanValueError(f"There is no file {path}.")
            name, content = source.name, source.read_bytes()
        else:
            source, content = None, base64.b64decode(data)
        doc = self.document
        put_back = self._snapshot()
        result: dict[str, Any] = doc.edit(lambda: open_file(doc, name, content, aircraft))
        if "pattern" in result:
            return {"pattern": result["pattern"]}
        if result.get("replaced"):
            self.path = source
            doc.undo_stack.clear()
            doc.redo_stack.clear()
            doc.changed = False
        try:
            return self._done(result, everything=True)
        except Exception:
            put_back()
            raise

    def _done(self, result: dict[str, Any], **how: Any) -> dict[str, Any]:
        """Send the new state, then the reply that ends the request."""
        self._send_state(**how)
        return {"result": result}

    def _on_save(self, name: str = "", replace: bool = False) -> dict[str, Any]:
        """Save beside the notebook."""
        if name:
            path = Path(name).expanduser()
            if path.suffix.lower() != ".json":
                path = path.with_name(path.name + ".json")
            if path.exists() and not replace:
                return {"exists": path.name}
            if not path.parent.is_dir():
                raise HyPlanValueError(f"There is no folder {path.parent}.")
        elif self.path is None:
            return {"ask": True}
        return {"saved": self.save(name or None).name}

    def _on_download(self) -> dict[str, Any]:
        """The plan as a file for the browser."""
        text = json.dumps(self.document.data, indent=1).encode()
        safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in self.document.data["name"]).strip()
        return {"file": {"name": f"{safe or 'flight'}.json", "data": base64.b64encode(text).decode()}}

    def _on_export(
        self, kinds: list[str], flights: list[str] | None = None,
        options: dict[str, Any] | None = None, folder: str | None = None, replace: bool = False,
    ) -> dict[str, Any]:
        """Files to download, or written to a folder.

        If some are in the folder already, nothing is written without
        *replace* and the answer names them under ``exists``.
        """
        problems: list[str] = []
        made = export(self.document, kinds, flights, options, problems)
        left_out = {"left_out": "\n".join(problems)} if problems else {}
        if folder is not None:
            where = Path(folder or ".").expanduser()
            exists = [name for name in made if (where / name).exists()]
            if exists and not replace:
                return {"exists": exists, "problem": (
                    f"Nothing was written, because {', '.join(exists)} is already there. "
                    "Choose another folder.")}
            where.mkdir(parents=True, exist_ok=True)
            for name, data in made.items():
                (where / name).write_bytes(data)
            return {"saved": list(made), "folder": str(where.resolve()), **left_out}
        name, data = next(iter(made.items())) if len(made) == 1 else (
            f"{self.document.data['name'] or 'flights'}.zip", zipped(made))
        return {"file": {"name": name, "data": base64.b64encode(data).decode()}, **left_out}

    # checks and ground

    def _on_ground(self, flight: str) -> dict[str, Any]:
        """Ground elevation under a flight."""
        flown = self.document.flown(flight)
        if flown.flight is None:
            return {"ground": None}
        end = float(flown.flight._knots[-1, 0])
        seconds = np.linspace(0.0, end, min(400, max(60, int(end / 30))))
        where = flown.flight._at(seconds)
        feet = elevations(where[:, 0], where[:, 1])
        return {"ground": {
            "flight": flight, "rev": flown.rev, "min": np.round(seconds / 60.0, 3).tolist(),
            "ft": [None if math.isnan(v) else round(v) for v in feet.tolist()]}}

    def _on_check_terrain(self, clearance_ft: float = 1000.0) -> dict[str, Any]:
        """Compare every flight with the terrain below it."""
        found = []
        for data in self.document.flights:
            flown = self.document.flown(data["id"])
            if flown.flight is None or flown.aircraft is None or flown.problem:
                continue
            issues = [i for i in validate_flight_plan(
                flown.plan, flown.aircraft, check_terrain=True,
                min_terrain_clearance=float(clearance_ft) * ureg.foot)
                if i.code.startswith("terrain")]
            found += [{"level": "warning", "flight": data["id"], "text": f"{data['name']}: {i.message}"}
                      for i in issues]
            if not issues:
                found.append({"level": "ok", "flight": data["id"],
                              "text": f"{data['name']}: at least {float(clearance_ft):,.0f} ft above the terrain."})
        return self._checked("terrain", found)

    def _on_check_airspace(self) -> dict[str, Any]:
        """Compare every flight with US special use airspace and restrictions."""
        from shapely.affinity import translate
        from shapely.geometry import LineString

        found = []
        for data in self.document.flights:
            flown = self.document.flown(data["id"])
            if flown.flight is None or flown.problem:
                continue
            knots = flown.flight._knots
            lon, lat = knots[:, 2], knots[:, 1]
            area = (float(np.floor(lon.min())), float(np.floor(lat.min())),
                    float(np.ceil(lon.max())), float(np.ceil(lat.max())))
            spaces = [*_layers._us_airspace("sua", area, 0), *_layers._us_airspace("sfra", area, 0),
                      *_layers._us_airspace("tfr", area, int(datetime.datetime.now().timestamp() // 3600))]
            path = LineString(np.column_stack([lon, lat]))
            hits = []
            # A flight across the date line has longitudes beyond 180.
            shifts = [0.0, *([360.0] if lon.max() > 180 else []), *([-360.0] if lon.min() < -180 else [])]
            for space in spaces:
                inside = [feet for shift in shifts
                          if path.intersects(there := translate(space.geometry, shift))
                          for feet in _heights_inside(knots, there)
                          if space.floor_ft <= feet and (space.ceiling_unlimited or feet <= space.ceiling_ft)]
                if inside:
                    hits.append(f"{space.name} ({space.airspace_class.lower()})")
            found += [{"level": "warning", "flight": data["id"],
                       "text": f"{data['name']} goes through {name}."} for name in dict.fromkeys(hits)]
            if not hits:
                found.append({"level": "ok", "flight": data["id"],
                              "text": f"{data['name']}: no US special use airspace or restrictions on the way."})
        return self._checked("airspace", found)

    def _checked(self, about: str, found: list[dict[str, str]]) -> dict[str, Any]:
        if self._checked_revs != self._revs():
            self._extra_checks = []  # those were about another route
        self._extra_checks = [
            *(c for c in self._extra_checks if c.get("about") != about),
            *({**c, "about": about} for c in found)]
        self._checked_revs = self._revs()
        return self._done({"message": ""})

    # layers

    def _add_layer(self, kind: str, settings: dict[str, Any], name: str | None = None) -> dict[str, Any]:
        if kind not in _layers.LAYER_KINDS:
            raise HyPlanValueError(f"There is no layer kind {kind!r}.")
        known = {s["key"] for s in _layers.LAYER_KINDS[kind].settings}
        if kind == "wms":
            known |= {"crs", "format", "supports", "times"}
        if unknown := sorted(set(settings) - known):
            raise HyPlanValueError(
                f"{kind} layers have no setting {', '.join(unknown)}; they have {', '.join(sorted(known))}.")
        layers, pictures = self.document.data["layers"], ("weather", "wms", "picture")
        label = name or _layers.LAYER_KINDS[kind].label
        layer = {"id": new_id(), "kind": kind, "name": unique(label, (x["name"] for x in layers)),
                 "visible": True, "opacity": 0.8 if kind in pictures else 1.0,
                 "settings": dict(settings)}
        # Pictures go under lines and names.
        under = [i for i, x in enumerate(layers) if x["kind"] in pictures]
        layers.insert((under[-1] + 1 if under else 0) if kind in pictures else len(layers), layer)
        return {"layer": layer["id"]}

    def _layer(self, layer: str) -> dict[str, Any]:
        for found in self.document.data["layers"]:
            if found["id"] == layer:
                return found  # type: ignore[no-any-return]
        raise HyPlanValueError("That layer is gone.")

    def _on_add_layer(self, kind: str, settings: dict[str, Any], name: str | None = None) -> dict[str, Any]:
        return self._done(self.document.edit(lambda: self._add_layer(kind, settings, name)))

    def _on_set_layer(self, layer: str, values: dict[str, Any]) -> dict[str, Any]:
        """Change a layer's name, visibility, opacity or some of its settings."""
        def change() -> None:
            found = self._layer(layer)
            for key, value in values.items():
                if key == "settings":
                    found["settings"] = {**found["settings"], **value}
                elif key in ("name", "visible", "opacity"):
                    found[key] = value
                else:
                    raise HyPlanValueError(f"A layer has no {key!r}.")
        self.document.edit(change)
        return self._done({"layer": layer})

    def _on_delete_layer(self, layer: str) -> dict[str, Any]:
        self.document.edit(lambda: self.document.data["layers"].remove(self._layer(layer)))
        return self._done({})

    def _on_order_layers(self, layers: list[str]) -> dict[str, Any]:
        """Drawing order, lowest first."""
        def change() -> None:
            held = self.document.data["layers"]
            held.sort(key=lambda x: layers.index(x["id"]) if x["id"] in layers else len(layers))
        self.document.edit(change)
        return self._done({})

    def _on_layer_set(self, data: str = "") -> dict[str, Any]:
        """Save all layers as a file, or add the layers in one."""
        if not data:
            text = json.dumps({"format": "hyplan-layers", "layers": self.document.data["layers"]}).encode()
            return {"file": {"name": "layers.json", "data": base64.b64encode(text).decode()}}
        try:
            content = json.loads(base64.b64decode(data))
        except ValueError:
            content = {}
        if not isinstance(content, dict) or content.get("format") != "hyplan-layers":
            raise HyPlanValueError("This is not a layer set.")

        def change() -> None:
            for layer in content["layers"]:
                made = self._add_layer(layer["kind"], layer.get("settings", {}), layer.get("name"))
                self._layer(made["layer"]).update(
                    visible=bool(layer.get("visible", True)), opacity=float(layer.get("opacity", 1.0)))
        self.document.edit(change)
        return self._done({})

    def _view(self, view: dict[str, Any], flight: str | None) -> _layers.View:
        return _layers.View(
            when=float(view["when"]), bounds=tuple(view["bounds"]), extent=tuple(view["extent"]),
            crs=str(view["crs"]), size=tuple(view["size"]), flight=flight, weather=self._weather)

    def _on_layer(self, layer: str, view: dict[str, Any], flight: str | None = None) -> dict[str, Any]:
        """Draw one layer; a problem belongs to the layer, not to the page."""
        try:
            return {"layer": layer, "content": _layers.draw(
                self.document, self._layer(layer), self._view(view, flight))}
        except HyPlanError as e:
            return {"layer": layer, "content": {"type": "problem", "note": str(e)}}
        except Exception as e:
            logger.exception("Could not draw the layer")
            return {"layer": layer, "content": {
                "type": "problem", "note": f"Could not draw this. {type(e).__name__}: {e}"}}

    def _on_slice(
        self, layer: str, view: dict[str, Any], top_ft: float, flight: str | None = None,
    ) -> dict[str, Any]:
        """The weather under a flight."""
        found = self._layer(layer)
        if found["kind"] == "wms":
            return {"slice": {"section": _layers.section_url(
                self.document, found["settings"], self._view(view, flight))}}
        return {"slice": _layers.draw_slice(
            self.document, found["settings"], self._view(view, flight), float(top_ft))}

    def _on_wms_contents(self, url: str) -> dict[str, Any]:
        return {"contents": _layers.wms_contents(url)}

    def _on_get_forecast(self, flight: str, source: str) -> dict[str, Any]:
        """Download winds around a flight, to plan with and to draw."""
        from ..winds import wind_field_from_plan

        data = self.document.flight(flight)
        flown = self.document.flown(flight)
        script = self.document.script(data)
        if flown.run is None or not flown.run.sequence or script.takeoff_time is None:
            raise HyPlanValueError("Add at least one point and a takeoff time first.")
        code = _FORECASTS[source]
        field = wind_field_from_plan(
            code, flown.run.sequence, utc(script.takeoff_time),
            takeoff_airport=script.start, return_airport=script.finish)
        # It covers this flight only, so each has its own; asking again replaces it.
        day = f"{utc(script.takeoff_time):%d %b %Y}"
        key = (data["id"], source, day)
        name = self._forecasts.get(key) or unique(
            f"{source}, {data['name']}, {day}", [*self._weather, *self.document.winds])
        self._forecasts[key] = name
        self.document.winds[name] = field
        self._keep_weather(name, weather_data(field))
        return self._done({"weather": name}, weather=True)


def _heights_inside(knots: Any, area: Any) -> list[float]:
    """Altitudes of a track at points about every mile inside an area."""
    from shapely import contains_xy

    gaps = np.hypot(np.diff(knots[:, 1]), np.diff(knots[:, 2]))
    feet: list[float] = []
    for k, gap in enumerate(gaps):
        share = np.linspace(0.0, 1.0, max(2, int(gap * 60) + 1))
        row = knots[k] + share[:, None] * (knots[k + 1] - knots[k])
        inside = contains_xy(area, row[:, 2], row[:, 1])
        feet += row[inside, 3].tolist()
    return feet
