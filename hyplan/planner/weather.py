"""Weather maps and slices for the planner.

Anything that gives values at times, heights and positions can be drawn: a
HyPlan wind field, an xarray dataset or netCDF file, or a function of your
own.  :func:`weather_data` turns each into :class:`WeatherData`.
"""

from __future__ import annotations

import datetime
import io
import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pyproj

from ..exceptions import HyPlanError, HyPlanValueError
from ..units import ureg

if TYPE_CHECKING:
    from .document import Flown

__all__ = ["FunctionData", "GridData", "WeatherData", "WindData", "weather_data"]

logger = logging.getLogger(__name__)

Floats = npt.NDArray[np.floating[Any]]

#: Color maps offered, by the name shown.  Each runs evenly from light to dark.
PALETTES = {"Blue": "Blues", "Green": "Greens", "Orange": "Oranges", "Purple": "Purples",
            "Gray": "Greys", "Viridis": "viridis_r", "Cividis": "cividis_r",
            "Blue to red": "RdBu_r", "Brown to green": "BrBG"}
FILLS = ("filled", "smooth", "lines", "filled and lines", "none")
WINDS = ("none", "barbs", "arrows", "streamlines")
_SPEED = "wind speed"
_NAMES = {
    "time": ("time", "valid_time", "datetime", "date"),
    "level": ("level", "lev", "plev", "isobaricinhpa", "pressure_level", "pressure", "isobaric"),
    "lat": ("lat", "latitude", "nav_lat", "y"), "lon": ("lon", "longitude", "nav_lon", "x")}
_LENGTHS = {"m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
            "kilometre": 1000.0, "kilometres": 1000.0, "foot": 0.3048,
            "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0, "ft": 0.3048, "feet": 0.3048}
_PRESSURES = {"": 1.0, "hpa": 1.0, "mb": 1.0, "mbar": 1.0, "millibar": 1.0, "millibars": 1.0,
              "hectopascal": 1.0, "hectopascals": 1.0, "pa": 0.01, "pascal": 0.01, "pascals": 0.01, "kpa": 10.0}
_U = ("u", "ua", "ugrd", "uwnd", "u_wind", "u_component_of_wind")
_V = ("v", "va", "vgrd", "vwnd", "v_wind", "v_component_of_wind")


def pressure_hpa(feet: Any) -> Any:
    """Pressure at an altitude in the standard atmosphere."""
    m = np.asarray(feet, dtype=float) * 0.3048
    low = 1013.25 * np.power(np.maximum(1.0 - 2.25577e-5 * np.minimum(m, 11000.0), 1e-9), 5.25588)
    middle = 226.32 * np.exp(-(np.clip(m, 11000.0, 20000.0) - 11000.0) / 6341.62)
    high = 54.7489 * np.power(216.65 / (216.65 + 0.001 * (np.maximum(m, 20000.0) - 20000.0)), 34.1632)
    return np.where(m <= 11000.0, low, np.where(m <= 20000.0, middle, high))


class WeatherData:
    """Values to draw on the map.

    Attributes:
        fields: Name of each field and its units.
        has_wind: Whether :meth:`wind` gives winds.
        times: When there is data, or None if it does not change with time.
    """

    fields: dict[str, str]
    has_wind = False
    times: list[datetime.datetime] | None = None

    def sample(self, name: str, when: Any, feet: Any, lat: Floats, lon: Floats) -> Floats:
        """Values of a field; NaN where there are none.

        Args:
            name: One of :attr:`fields`.
            when: Seconds since 1970, one or one per position.
            feet: Altitude above sea level, one or one per position.
            lat: Latitudes.
            lon: Longitudes, -180 to 180.
        """
        raise NotImplementedError

    def wind(self, when: Any, feet: Any, lat: Floats, lon: Floats) -> tuple[Floats, Floats]:
        """Eastward and northward wind in m/s."""
        raise HyPlanValueError("This data has no winds.")


@dataclass
class GridData(WeatherData):
    """Values on a grid of time, pressure, latitude and longitude.

    Args:
        values: Arrays ordered time, level, latitude, longitude.  Dimensions
            that are not there have length one.
        lats: Latitudes, in either order.
        lons: Longitudes.
        seconds: Seconds since 1970, or None.
        levels: Pressures in hPa, or None.
        fields: Units of each array.
        winds: Names of the eastward and northward wind, if they are there.
    """

    values: dict[str, Floats]
    lats: Floats
    lons: Floats
    seconds: Floats | None = None
    levels: Floats | None = None
    fields: dict[str, str] = field(default_factory=dict)
    winds: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        for axis, name in ((1, "levels"), (2, "lats")):
            at = getattr(self, name)
            if at is not None and len(at) > 1 and at[0] > at[-1]:
                setattr(self, name, at[::-1])
                self.values = {k: np.flip(v, axis) for k, v in self.values.items()}
        self._order_lons()
        self.has_wind = self.winds is not None
        self.fields = {k: self.fields.get(k, "") for k in self.values}
        if self.winds:
            self.fields = {_SPEED: "m/s", **self.fields}
        if self.seconds is not None:
            self.times = [datetime.datetime.fromtimestamp(float(t), datetime.timezone.utc)
                          for t in self.seconds]

    def _order_lons(self) -> None:
        """Put longitudes in increasing order, starting east of the widest gap.

        A region across the date line would otherwise seem to go around the globe.
        """
        lons = np.asarray(self.lons, dtype=float)
        order = np.argsort(lons, kind="stable")
        lons = lons[order]
        if len(lons) > 1:
            gaps = np.diff(lons)
            k = int(np.argmax(gaps))
            outside = lons[0] + 360.0 - lons[-1]
            if gaps[k] > outside and (gaps[k] > 180.0 or gaps[k] > 3 * np.median(gaps)):
                lons = np.concatenate([lons[k + 1:], lons[:k + 1] + 360.0])
                order = np.roll(order, -(k + 1))
        if (order != np.arange(len(order))).any():
            self.values = {n: np.take(v, order, axis=-1) for n, v in self.values.items()}
        self.lons = lons

    def sample(self, name: str, when: Any, feet: Any, lat: Floats, lon: Floats) -> Floats:
        if name == _SPEED and self.winds:
            return np.asarray(np.hypot(*self.wind(when, feet, lat, lon)))
        if name not in self.values:
            raise HyPlanValueError(f"There is no field {name!r}.")
        return self._interpolate(self.values[name], when, feet, lat, lon)

    def wind(self, when: Any, feet: Any, lat: Floats, lon: Floats) -> tuple[Floats, Floats]:
        if not self.winds:
            return super().wind(when, feet, lat, lon)
        u, v = (self._interpolate(self.values[n], when, feet, lat, lon) for n in self.winds)
        return u, v

    def _interpolate(self, data: Floats, when: Any, feet: Any, lat: Floats, lon: Floats) -> Floats:
        """Linear in every dimension."""
        lat = np.asarray(lat, dtype=float)
        size = lat.shape
        step = float(self.lons[1] - self.lons[0]) if len(self.lons) > 1 else 360.0
        east = self.lons[0] + (np.asarray(lon, dtype=float) - self.lons[0]) % 360.0
        lons = self.lons
        if self.lons[-1] - self.lons[0] + step > 359.9 and len(lons) > 1:  # all the way around
            lons = np.append(lons, lons[0] + 360.0)
            data = np.concatenate([data, data[..., :1]], axis=-1)
        else:
            # A hair west of the first column would otherwise wrap to the far side.
            east = np.where(east > lons[0] + 360.0 - 1e-6, lons[0], east)
        axes: list[tuple[Floats | None, Any]] = [
            (self.seconds, when), (self.levels, pressure_hpa(feet)), (self.lats, lat), (lons, east)]
        corners: list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], Floats]] = []
        outside = np.zeros(size, dtype=bool)
        for at, want in axes:
            want = np.broadcast_to(np.asarray(want, dtype=float), size)
            if at is None or len(at) == 1:
                zero = np.zeros(size, dtype=np.intp)
                corners.append((zero, zero, np.zeros(size)))
                continue
            outside |= (want < at[0] - 1e-6) | (want > at[-1] + 1e-6) | ~np.isfinite(want)
            k = np.clip(np.searchsorted(at, want) - 1, 0, len(at) - 2)
            corners.append((k, k + 1, np.clip((want - at[k]) / (at[k + 1] - at[k]), 0.0, 1.0)))
        total = np.zeros(size)
        for pick in range(16):
            weight = np.ones(size)
            index = []
            for axis, (low, high, share) in enumerate(corners):
                upper = pick >> axis & 1
                weight = weight * (share if upper else 1.0 - share)
                index.append(high if upper else low)
            if weight.any():
                total += np.where(weight > 0, weight * data[tuple(index)], 0.0)
        total[outside] = np.nan
        return total


class WindData(WeatherData):
    """Any HyPlan wind field, asked on a coarse grid of its own."""

    has_wind = True

    def __init__(self, source: Any):
        self.source = source
        self.fields = {_SPEED: "m/s"}

    def wind(self, when: Any, feet: Any, lat: Floats, lon: Floats) -> tuple[Floats, Floats]:
        lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
        whens, heights = (np.broadcast_to(np.asarray(x, dtype=float), lat.shape) for x in (when, feet))
        u, v = np.full(lat.shape, np.nan), np.full(lat.shape, np.nan)
        known: dict[tuple[int, ...], tuple[float, float]] = {}
        for i in np.ndindex(lat.shape):
            if not (math.isfinite(lat[i]) and math.isfinite(lon[i])):  # off the globe
                continue
            # Half a degree, 1000 ft and 10 minutes are close enough to draw.
            key = (round(float(lat[i]) * 2), round(float(lon[i]) * 2),
                   round(float(heights[i]) / 1000), round(float(whens[i]) / 600))
            if key not in known:
                try:
                    got = self.source.wind_at(
                        key[0] / 2, key[1] / 2, key[2] * 1000 * ureg.foot,
                        datetime.datetime.fromtimestamp(key[3] * 600, datetime.timezone.utc))
                    known[key] = tuple(float(x.m_as("m/s")) for x in got)  # type: ignore[assignment]
                except (HyPlanError, ValueError):
                    known[key] = (math.nan, math.nan)
            u[i], v[i] = known[key]
        return u, v

    def sample(self, name: str, when: Any, feet: Any, lat: Floats, lon: Floats) -> Floats:
        return np.asarray(np.hypot(*self.wind(when, feet, lat, lon)))


class FunctionData(WeatherData):
    """Values from a function of your own.

    Args:
        function: Called with a time, an altitude in feet, and arrays of
            latitude and longitude.  Returns an array of the same shape.
        label: What the values are.
        units: Their units.
    """

    def __init__(self, function: Callable[..., Any], label: str = "value", units: str = ""):
        self.function = function
        self.fields = {label: units}

    def sample(self, name: str, when: Any, feet: Any, lat: Floats, lon: Floats) -> Floats:
        lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
        when, feet = np.asarray(when, dtype=float), np.asarray(feet, dtype=float)
        if when.ndim == 0 and feet.ndim == 0:
            return self._ask(float(when), float(feet), lat, lon)
        when, feet = np.broadcast_to(when, lat.shape), np.broadcast_to(feet, lat.shape)
        out = np.full(lat.shape, np.nan)
        for height in np.unique(feet):
            for time in np.unique(when[feet == height]):
                here = (feet == height) & (when == time)
                out[here] = self._ask(float(time), float(height), lat[here], lon[here])
        return out

    def _ask(self, when: float, feet: float, lat: Floats, lon: Floats) -> Floats:
        time = datetime.datetime.fromtimestamp(when, datetime.timezone.utc)
        out = np.asarray(self.function(time, feet, lat, lon), dtype=float)
        return np.broadcast_to(out, lat.shape)


def weather_data(source: Any, label: str = "value", units: str = "") -> WeatherData:
    """Make something drawable.

    Args:
        source: A HyPlan wind field, an xarray Dataset or DataArray, the path
            of a netCDF file, or a function for :class:`FunctionData`.
            Datasets must be on a latitude and longitude grid; regrid
            projected data first.  Of any other dimension, such as ensemble
            members, the first entry is used.
        label: What a function's values are.
        units: Their units.
    """
    if isinstance(source, WeatherData):
        return source
    if isinstance(source, (str, Path)):
        try:
            import xarray as xr
        except ImportError:
            raise HyPlanValueError('Reading netCDF files needs xarray: pip install "hyplan[planner]"') from None
        try:
            opened = xr.open_dataset(source)
        except ValueError:
            if find_spec("netCDF4") or find_spec("h5netcdf"):
                raise
            raise HyPlanValueError('Reading netCDF files needs netcdf4: pip install "hyplan[planner]"') from None
        with opened as data:
            return _from_xarray(data)
    if hasattr(source, "_u_data"):
        return GridData(
            {"eastward wind": source._u_data, "northward wind": source._v_data},
            source._lats, source._lons, source._times, source._levs,
            {"eastward wind": "m/s", "northward wind": "m/s"}, ("eastward wind", "northward wind"))
    if hasattr(source, "wind_at"):
        return WindData(source)
    if hasattr(source, "to_dataset") or hasattr(source, "data_vars"):
        return _from_xarray(source)
    if callable(source):
        return FunctionData(source, label, units)
    raise HyPlanValueError(f"Cannot draw a {type(source).__name__} as weather.")


def _find_axes(data: Any) -> dict[str, str]:
    """Names of the coordinates to use for time, level, latitude and longitude."""
    found: dict[str, str] = {}
    flat = [str(c) for c in [*data.dims, *data.coords] if c in data.coords and data[c].ndim == 1]
    projected = any(v.ndim == 2 and str(c).lower() in (*_NAMES["lat"], *_NAMES["lon"])
                    for c, v in data.variables.items())
    for axis, names in _NAMES.items():
        # y and x may be meters, angles or rows, so they come last and are checked.
        options = [c for c in flat if c.lower() in names and c.lower() not in ("y", "x")]
        options += [c for c in flat if c.lower() in names and c.lower() in ("y", "x")
                    and not projected and _in_degrees(data[c], 90.0 if axis == "lat" else 360.0)]
        if options:
            found[axis] = options[0]
    if "lat" not in found or "lon" not in found:
        if any(str(c).lower() in (*_NAMES["lat"], *_NAMES["lon"]) for c in [*data.dims, *data.coords]):
            raise HyPlanValueError(
                "This data is on a projected grid. Regrid it to one-dimensional latitudes and longitudes first.")
        raise HyPlanValueError("The data needs latitude and longitude coordinates.")
    along = [data[c].dims[0] for c in found.values()]
    if len(set(along)) < len(along):
        raise HyPlanValueError("The data has nothing on a latitude and longitude grid.")
    for axis in ("time", "level"):
        for d in data.dims:
            if axis not in found and str(d).lower() in _NAMES[axis] and data.sizes[d] > 1:
                raise HyPlanValueError(f"The dimension {str(d)!r} has no values. Add a coordinate for it.")
    return found


def _in_degrees(coordinate: Any, most: float) -> bool:
    at, units = coordinate.to_numpy(), str(coordinate.attrs.get("units", "")).lower()
    return (at.dtype.kind in "fiu" and bool((np.abs(at) <= most).all())
            and units not in _LENGTHS and not units.startswith(("rad", "microrad")))


def _seconds(times: Any) -> Floats | None:
    """Seconds since 1970; None for a single time that cannot be read."""
    if times.dtype.kind == "M":
        return np.asarray(times.astype("datetime64[ns]").astype(np.int64) / 1e9)
    try:  # other calendars
        return np.array([datetime.datetime(
            t.year, t.month, t.day, t.hour, t.minute, t.second, tzinfo=datetime.timezone.utc).timestamp()
            for t in times])
    except (AttributeError, ValueError):
        if len(times) == 1:
            return None
        raise HyPlanValueError(
            "The times of this data cannot be read as dates. Convert them to datetime64 first.") from None


def _levels(coordinate: Any) -> Floats:
    """Pressures in hPa, also from altitudes."""
    levels = np.asarray(coordinate.to_numpy(), dtype=float)
    units = str(coordinate.attrs.get("units", "")).strip()
    if units.lower() in _PRESSURES:
        return np.asarray(levels * _PRESSURES[units.lower()])
    if units.lower() in _LENGTHS:
        return np.asarray(pressure_hpa(levels * _LENGTHS[units.lower()] / 0.3048))
    if len(levels) > 1:
        raise HyPlanValueError(
            f"The levels of this data are in {units!r}. They must be pressures, or altitudes in meters or feet.")
    return levels


def _from_xarray(data: Any) -> GridData:
    if not hasattr(data, "data_vars"):
        data = data.to_dataset(name=data.name or "value")
    found = _find_axes(data)
    for name in found.values():
        on = data[name].dims[0]
        if on != name:  # such as valid_time along step
            data = data.swap_dims({on: name})
    for axis in ("time", "level", "lat"):
        if axis in found and not data.indexes[found[axis]].is_monotonic_increasing:
            data = data.sortby(found[axis])
    values, units = {}, {}
    for name, array in data.data_vars.items():
        if found["lat"] not in array.dims or found["lon"] not in array.dims or array.dtype.kind not in "fiu":
            continue
        for axis in ("time", "level"):
            at = found.get(axis)
            if at is None or at not in array.dims:
                array = array.expand_dims(f"_{axis}")
                if at is not None and at in data.dims and data.sizes[at] > 1:
                    array = array.isel({f"_{axis}": [0] * data.sizes[at]})
        order = [found[a] if found.get(a) in array.dims else f"_{a}" for a in ("time", "level")]
        other = [d for d in array.dims if d not in (*order, found["lat"], found["lon"])]
        if any(array.sizes[d] > 1 for d in other):
            logger.warning("%s: only the first entry of %s is used. Choose another with .isel() or .sel().",
                           name, ", ".join(str(d) for d in other if array.sizes[d] > 1))
        array = array.isel(dict.fromkeys(other, 0))
        values[str(name)] = array.transpose(
            *order, found["lat"], found["lon"]).to_numpy().astype(float)
        units[str(name)] = str(array.attrs.get("units", ""))
    if not values:
        raise HyPlanValueError("The data has nothing on a latitude and longitude grid.")
    seconds = _seconds(data[found["time"]].to_numpy()) if "time" in found else None
    levels = _levels(data[found["level"]]) if "level" in found else None
    by_name = {k.lower(): k for k in values}
    u, v = (next((by_name[n] for n in names if n in by_name), None) for names in (_U, _V))
    return GridData(values, data[found["lat"]].to_numpy().astype(float),
                    data[found["lon"]].to_numpy().astype(float), seconds, levels, units,
                    (u, v) if u and v else None)


# ----------------------------------------------------------------------
# Pictures
# ----------------------------------------------------------------------

@dataclass
class Picture:
    """A transparent PNG and what its colors mean."""

    png: bytes
    legend: dict[str, Any] | None
    note: str = ""


def _limits(values: Floats, settings: Mapping[str, Any]) -> Floats:
    """Color steps: as set, or round numbers around the values."""
    from matplotlib.ticker import MaxNLocator

    low, high = ("" if settings.get(k) is None else str(settings[k]).strip() for k in ("low", "high"))
    steps = max(2, min(30, int(settings.get("steps") or 8)))
    good = values[np.isfinite(values)]
    if not low or not high:
        if not good.size:
            return np.array([0.0, 1.0])
        a = float(low) if low else float(np.percentile(good, 1))
        b = float(high) if high else float(np.percentile(good, 99))
        if b <= a and high:
            a = b - max(1e-6, abs(b) * 0.01)
        elif b <= a:
            b = a + max(1e-6, abs(a) * 0.01)
        ticks = np.asarray(MaxNLocator(steps).tick_values(a, b), dtype=float)
        # A limit that is set is kept exactly, without a step a rounding error away.
        hair = 1e-6 * (b - a)
        if low:
            ticks = np.array([a, *ticks[ticks > a + hair]])
        if high:
            ticks = np.array([*ticks[ticks < b - hair], b])
        return ticks if len(ticks) > 1 else np.array([a, b])
    first, last = float(low), float(high)
    if last <= first:
        raise HyPlanValueError("The highest color limit must be above the lowest.")
    return np.linspace(first, last, steps + 1)


def _figure(width: int, height: int) -> tuple[Any, Any]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(width / 100, height / 100), dpi=100)
    FigureCanvasAgg(figure)
    figure.patch.set_alpha(0)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set_axis_off()
    return figure, axes


def _png(figure: Any) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", transparent=True)
    return buffer.getvalue()


def _masked(values: Floats) -> Any:
    return np.ma.array(values, mask=~np.isfinite(values))  # type: ignore[no-untyped-call]


def _paint(
    axes: Any, x: Floats, y: Floats, values: Floats, settings: Mapping[str, Any], title: str,
) -> dict[str, Any] | None:
    """Draw a field; returns its legend."""
    from matplotlib import colormaps
    from matplotlib.colors import BoundaryNorm, to_hex

    how = settings.get("fill") or "filled"
    if how == "none" or not np.isfinite(values).any():
        return None
    limits = _limits(values, settings)
    colors = colormaps[PALETTES.get(str(settings.get("palette")), "Blues")]
    norm = BoundaryNorm(limits, colors.N, extend="both")
    masked = _masked(values)
    if how == "smooth":
        axes.pcolormesh(x, y, masked, cmap=colors, vmin=limits[0], vmax=limits[-1], shading="gouraud")
    elif how in ("filled", "filled and lines"):
        axes.contourf(x, y, masked, levels=limits, cmap=colors, norm=norm, extend="both")
    if how in ("lines", "filled and lines"):
        drawn = axes.contour(x, y, masked, levels=limits, colors="#17212b", linewidths=0.8)
        axes.clabel(drawn, fontsize=8, fmt="%g")
    middle = (limits[:-1] + limits[1:]) / 2
    return {"title": title, "limits": [float(f"{v:.6g}") for v in limits],
            "colors": [] if how == "lines" else [to_hex(colors(norm(v))) for v in middle]}


def map_picture(
    data: WeatherData, settings: Mapping[str, Any], when: float, feet: float,
    extent: tuple[float, float, float, float], crs: str, size: tuple[int, int],
) -> Picture:
    """Draw a field and winds for one map view.

    Args:
        data: What to draw.
        settings: ``field``, ``fill``, ``winds``, ``palette``, ``low``,
            ``high`` and ``steps``.
        when: Seconds since 1970.
        feet: Altitude.
        extent: West, south, east and north edges in *crs*.
        crs: Projection of the map.
        size: Width and height in pixels.
    """
    width, height = (max(50, min(2400, int(s))) for s in size)
    figure, axes = _figure(width, height)
    axes.set_xlim(extent[0], extent[2])
    axes.set_ylim(extent[1], extent[3])
    to_degrees = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def grid(spacing: float, shift: float = 0.0) -> tuple[Floats, Floats, Floats, Floats]:
        across, up = max(3, round(width / spacing)), max(3, round(height / spacing))
        x = np.linspace(extent[0], extent[2], across + 1)
        y = np.linspace(extent[1], extent[3], up + 1)
        x, y = x + shift * (x[1] - x[0]), y + shift * (y[1] - y[0])
        xx, yy = np.meshgrid(x, y)
        lon, lat = to_degrees.transform(xx, yy)
        bad = ~np.isfinite(lon) | ~np.isfinite(lat) | (np.abs(lat) > 90)
        return x, y, np.where(bad, np.nan, lat), np.where(bad, np.nan, (lon + 180) % 360 - 180)

    name = str(settings.get("field") or next(iter(data.fields)))
    legend, note, seen = None, "", False
    if (settings.get("fill") or "filled") != "none":
        x, y, lat, lon = grid(20 if isinstance(data, WindData) else 6)
        values = data.sample(name, when, feet, lat, lon)
        seen = bool(np.isfinite(values).any())
        units = data.fields.get(name, "")
        legend = _paint(axes, x, y, values, settings, f"{name} ({units})" if units else name)
    winds = settings.get("winds") or "none"
    if winds != "none" and data.has_wind:
        # Barbs and arrows are kept off the edges.
        x, y, lat, lon = grid(12) if winds == "streamlines" else grid(48, 0.5)
        u, v = data.wind(when, feet, lat, lon)
        seen = seen or bool(np.isfinite(u).any())
        right, up = _on_map(u, v, lat, lon, crs)
        xx, yy = np.meshgrid(x, y)
        if winds == "streamlines":
            # Evenly spaced axes are needed here, so draw in pixels.
            axes.streamplot(x, y, _masked(right), _masked(up),
                            color="#17212b", linewidth=0.9, arrowsize=0.9, density=1.3)
            axes.set_xlim(extent[0], extent[2])
            axes.set_ylim(extent[1], extent[3])
        else:
            ok = np.isfinite(right) & np.isfinite(up)
            args = (xx[ok], yy[ok], right[ok] * 1.943844, up[ok] * 1.943844)
            if ok.any() and winds == "barbs":
                axes.barbs(*args, length=6, linewidth=0.8, color="#17212b", flip_barb=lat[ok] < 0)
            elif ok.any():
                axes.quiver(*args, color="#17212b", width=0.0016, scale=2200, pivot="middle")
    if not seen:
        note = "No data here at this time and height."
    return Picture(_png(figure), legend, note)


def _on_map(u: Floats, v: Floats, lat: Floats, lon: Floats, crs: str) -> tuple[Floats, Floats]:
    """Turn winds from east and north to the map's right and up."""
    to_map = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    near = np.clip(lat, -89.9, 89.9)
    step = 0.01
    x0, y0 = to_map.transform(lon, near)
    x1, y1 = to_map.transform(lon, near + step)
    north = np.arctan2(y1 - y0, x1 - x0)
    speed, toward = np.hypot(u, v), np.arctan2(v, u) - math.pi / 2  # from north, anticlockwise
    return speed * np.cos(north + toward), speed * np.sin(north + toward)


def slice_picture(
    data: WeatherData, settings: Mapping[str, Any], flown: Flown, top_ft: float,
    size: tuple[int, int] = (900, 220),
) -> Picture:
    """Draw a field under a flight: minutes across, altitude up."""
    flight = flown.flight
    if flight is None:
        raise HyPlanValueError("This flight cannot be flown yet.")
    figure, axes = _figure(*size)
    end = float(flight._knots[-1, 0])
    seconds = np.linspace(0.0, end, 181)
    feet = np.linspace(0.0, top_ft, 61)
    where = flight._at(seconds)
    tt, ff = np.meshgrid(seconds, feet)
    lat, lon = np.broadcast_to(where[:, 0], tt.shape), np.broadcast_to(where[:, 1], tt.shape)
    when = flight.takeoff_time.timestamp() + tt
    name = str(settings.get("field") or next(iter(data.fields)))
    values = data.sample(name, when, ff, lat, lon)
    units = data.fields.get(name, "")
    how = dict(settings)
    if how.get("fill") == "none":
        how["fill"] = "filled"
    legend = _paint(axes, seconds, feet, values, how, f"{name} ({units})" if units else name)
    axes.set_xlim(0.0, end)
    axes.set_ylim(0.0, top_ft)
    return Picture(_png(figure), legend, "" if legend else "No data along this flight.")
