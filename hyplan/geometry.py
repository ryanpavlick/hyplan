"""Geodesic geometry utilities.

Coordinate conversions, distance calculations, and geometric operations
on the WGS84 ellipsoid. All distance and bearing calculations use
Vincenty's inverse and direct formulae via the ``pymap3d`` library.


Geometry references
-------------------
Vincenty, T. (1975). Direct and inverse solutions of geodesics on the
ellipsoid with application of nested equations. *Survey Review*, 23(176),
88-93. doi:10.1179/sre.1975.23.176.88

Hirsch, M. (2018). PyMap3D: 3-D coordinate conversions for terrestrial
and geospace environments. *Journal of Open Source Software*, 3(23), 580.
doi:10.21105/joss.00580
"""

from __future__ import annotations

import datetime
import logging
import random
import warnings
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
import shapely
from pint import Quantity
from pymap3d.lox import meanm
from pymap3d.vincenty import vdist
from pyproj import CRS, Transformer
from shapely.affinity import affine_transform, translate
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import triangulate, unary_union
from shapely.validation import explain_validity

from .exceptions import HyPlanRuntimeError, HyPlanTypeError, HyPlanValueError

logger = logging.getLogger(__name__)


def wrap_to_180(lon: float | np.ndarray[Any, np.dtype[Any]]) -> float | np.ndarray[Any, np.dtype[Any]]:
    """
    Wrap angle(s) to the range [-180, 180) degrees.

    Args:
        lon (float or array-like): Angle(s) in degrees.

    Returns:
        numpy.ndarray or float: Angle(s) wrapped to [-180, 180).
    """
    wrapped: np.ndarray[Any, np.dtype[Any]] = np.squeeze(
        np.mod(np.array(lon) + 180.0, 360.0) - 180.0)
    return wrapped


def wrap_to_360(angle: float | np.ndarray[Any, np.dtype[Any]]) -> np.ndarray[Any, np.dtype[Any]]:
    """
    Wrap angle(s) to the range [0, 360) degrees.

    Args:
        angle (float or array-like): Angle(s) in degrees.

    Returns:
        numpy.ndarray: Angle(s) wrapped to [0, 360).
    """
    return np.squeeze(np.mod(np.array(angle), 360.0))  # type: ignore[no-any-return]  # numpy reduction returns Any


_timezone_finder = None


def _import_timezonefinder() -> Any:
    """Import ``timezonefinder.TimezoneFinder`` or raise a clear error."""
    try:
        from timezonefinder import TimezoneFinder
        return TimezoneFinder
    except ImportError as e:
        raise HyPlanRuntimeError(
            "get_timezone requires the 'timezonefinder' package. "
            "Install it with: pip install timezonefinder"
        ) from e


def _is_numba_locator_failure(exc: BaseException) -> bool:
    """Identify the specific numba caching failure we know how to recover from.

    When numba's ``@njit(cache=True)`` decorators can't determine where to
    write their cache, they raise ``RuntimeError`` with a message of the
    form ``"cannot cache function '...': no locator available for file
    '...'"``. This shows up in some environments (transient ``__pycache__``
    state, unusual install layouts, certain Python path resolutions) when
    ``timezonefinder`` first JIT-compiles its polygon-test routines. It is
    safely recoverable by disabling numba JIT and re-importing
    ``timezonefinder`` to pick up its non-numba fallback.
    """
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc)
    return "no locator available" in msg and "cache" in msg


def _disable_numba_and_reimport_timezonefinder() -> Any:
    """Force ``timezonefinder`` to use its pure-Python fallback path.

    Sets ``NUMBA_DISABLE_JIT=1`` and evicts ``timezonefinder`` and ``numba``
    from ``sys.modules`` so the next import re-runs ``utils_numba.py``'s
    ``except ImportError: ... _numba_replacements`` branch (or skips
    ``cache=True`` entirely under disabled JIT). Returns the freshly
    imported ``TimezoneFinder`` class.
    """
    import os
    import sys

    os.environ["NUMBA_DISABLE_JIT"] = "1"
    for mod in [m for m in sys.modules if m == "numba" or m.startswith(("numba.", "timezonefinder.")) or m == "timezonefinder"]:
        del sys.modules[mod]
    return _import_timezonefinder()


def _get_timezone_finder() -> Any:
    """Lazily instantiate a single ``TimezoneFinder``.

    ``TimezoneFinder()`` loads tens of MB of polygon data on first use, so
    we keep a module-level singleton instead of constructing one per call.

    Includes a one-shot recovery path for the known
    ``RuntimeError: cannot cache function ... no locator available``
    failure that ``timezonefinder``'s numba-decorated functions can raise
    in some environments. If the standard instantiation hits that error,
    we disable numba JIT process-wide and re-import ``timezonefinder`` so
    it falls back to the pure-Python implementations bundled in
    ``timezonefinder._numba_replacements``. Any other failure is re-raised
    unchanged.
    """
    global _timezone_finder
    if _timezone_finder is not None:
        return _timezone_finder

    TimezoneFinder = _import_timezonefinder()
    try:
        _timezone_finder = TimezoneFinder()
    except RuntimeError as e:
        if not _is_numba_locator_failure(e):
            raise
        logger.warning(
            "timezonefinder hit a numba caching error (%s); falling back to "
            "the pure-Python implementation by disabling numba JIT.",
            e,
        )
        TimezoneFinder = _disable_numba_and_reimport_timezonefinder()
        try:
            _timezone_finder = TimezoneFinder()
        except Exception as e2:
            raise HyPlanRuntimeError(
                "TimezoneFinder() failed even after disabling numba JIT. "
                "This usually indicates a deeper environment issue with the "
                "'timezonefinder' install. See: "
                "https://timezonefinder.michelfe.it/"
            ) from e2
    return _timezone_finder


@lru_cache(maxsize=1024)
def get_timezone(latitude: float, longitude: float) -> str:
    """Return the IANA timezone name for a lat/lon (e.g. ``'America/Los_Angeles'``).

    Args:
        latitude: Latitude in decimal degrees, in [-90, 90].
        longitude: Longitude in decimal degrees, in [-180, 180].

    Returns:
        IANA timezone name string. Coordinates over open ocean may return
        an ``'Etc/GMT±N'`` zone.

    Raises:
        HyPlanValueError: If coordinates are out of range or no timezone
            can be determined for the location.
        HyPlanRuntimeError: If the optional ``timezonefinder`` package is
            not installed.
    """
    if not -90.0 <= latitude <= 90.0:
        raise HyPlanValueError(f"latitude {latitude} out of range [-90, 90]")
    if not -180.0 <= longitude <= 180.0:
        raise HyPlanValueError(f"longitude {longitude} out of range [-180, 180]")
    tf = _get_timezone_finder()
    tz = tf.timezone_at(lat=latitude, lng=longitude)
    if tz is None:
        raise HyPlanValueError(
            f"Could not determine timezone for ({latitude}, {longitude})"
        )
    return str(tz)


def _validate_polygon(polygon: Polygon | None) -> bool | None:
    """
    Validate the input polygon and ensure it is a single, non-empty, valid Shapely Polygon.

    Args:
        polygon (Optional[Polygon]): The polygon to validate. Can be None.

    Raises:
        ValueError: If the polygon is invalid for any of the following reasons:
            - It is not a Shapely Polygon.
            - It is a MultiPolygon.
            - It is empty or has insufficient points.
            - It is invalid (e.g., self-intersecting).

    Returns:
        None: This function performs validation only and raises an error if the input is invalid.

    Notes:
        - If the polygon is None, the function assumes no validation is needed.
        - Uses Shapely's built-in validation for geometry validity checks.
    """
    if polygon is None:
        logger.debug("Polygon validation skipped because input is None.")
        return None  # No validation needed for None

    if not isinstance(polygon, Polygon):
        if isinstance(polygon, MultiPolygon):
            raise HyPlanValueError(
                "MultiPolygon input is not supported. Provide a single Polygon."
            )
        raise HyPlanValueError(f"Input must be a Shapely Polygon. Received type: {type(polygon)}.")

    if polygon.is_empty:
        raise HyPlanValueError("Input polygon is empty.")

    if len(polygon.exterior.coords) < 4:
        raise HyPlanValueError(
            "Input polygon has insufficient points to form a valid geometry."
        )

    if not polygon.is_valid:
        raise HyPlanValueError(
            f"Input polygon is invalid: {explain_validity(polygon)}"
        )

    logger.debug("Polygon validation passed.")
    return True


def calculate_geographic_mean(geometry: BaseGeometry | list[BaseGeometry]) -> Point:
    """
    Calculate the geographic mean of coordinates from a Shapely geometry
    or a list of Shapely geometries using pymap3d.lox.meanm.

    Args:
        geometry (LineString, Polygon, Point, or list): A single Shapely geometry or a list of Shapely geometries.

    Returns:
        Point: Geographic mean as a Shapely Point.
    """
    # Ensure input is a single geometry or a list of geometries
    if isinstance(geometry, (LineString, Polygon, Point)):
        geometries = [geometry]
    elif isinstance(geometry, list) and all(isinstance(geom, (LineString, Polygon, Point)) for geom in geometry):
        geometries = geometry
    else:
        raise HyPlanTypeError("Input must be a Shapely geometry or a list of Shapely geometries.")

    # Collect all coordinates from the geometries
    coords = []
    for geom in geometries:
        if isinstance(geom, Point):
            coords.append((geom.x, geom.y))
        elif isinstance(geom, LineString):
            coords.extend(list(geom.coords))
        elif isinstance(geom, Polygon):
            coords.extend(list(geom.exterior.coords))

    if not coords:
        raise HyPlanValueError("No valid coordinates found in the provided geometries.")

    # Separate latitudes and longitudes
    lats = [coord[1] for coord in coords]
    lons = [coord[0] for coord in coords]

    # Calculate the geographic mean
    lat_mean, lon_mean = meanm(lats, lons)

    # Return as a Shapely Point
    return Point(lon_mean, lat_mean)



@lru_cache(maxsize=512)
def _utm_crs_from_epsg(epsg: int) -> CRS:
    return CRS.from_epsg(epsg)


@lru_cache(maxsize=512)
def _utm_transformers_from_epsg(epsg: int) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Build (and cache) the WGS84↔UTM transform pair for a UTM EPSG code.

    ``Transformer.from_crs`` is expensive; callers in swath/Dubins loops
    hit the same handful of UTM zones repeatedly, so cache per EPSG code.
    """
    utm_crs = _utm_crs_from_epsg(epsg)
    wgs84_to_utm = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True).transform
    utm_to_wgs84 = Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True).transform
    return wgs84_to_utm, utm_to_wgs84


def get_utm_crs(lon: float, lat: float) -> CRS:
    """
    Determine the UTM CRS for a given WGS84 coordinate.

    UTM zones are determined arithmetically from longitude (6° wide) and
    hemisphere from latitude, so we compute the EPSG code directly instead
    of querying pyproj's CRS database — this is both faster and exact.

    Args:
        lon (float): Longitude in decimal degrees (WGS84).
        lat (float): Latitude in decimal degrees (WGS84).

    Returns:
        CRS: The appropriate UTM CRS for the coordinate. Latitudes outside
            UTM's defined validity range (84°N to 80°S) still map to the
            nearest UTM zone, with a warning logged — polar work should use
            a polar stereographic CRS instead.
    """
    if lat > 84.0 or lat < -80.0:
        logger.warning(
            f"Latitude {lat:.2f}° is outside the UTM validity range "
            "(84°N to 80°S); UTM distances and areas will be severely "
            "distorted. Consider a polar stereographic CRS for polar work."
        )
    zone = int((lon + 180.0) / 6.0) + 1
    if zone < 1:
        zone = 1
    elif zone > 60:
        zone = 60
    epsg = (32600 if lat >= 0 else 32700) + zone
    return _utm_crs_from_epsg(epsg)



def get_utm_transforms(geometry: BaseGeometry | list[BaseGeometry]) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """
    Get the UTM CRS and transformation functions to/from WGS84 for a Shapely geometry or a list of geometries.

    Args:
        geometry (BaseGeometry or list of BaseGeometry): A single Shapely geometry object or a list of geometries.

    Returns:
        Tuple[Callable[..., Any], Callable]: Transformation functions:
            - `wgs84_to_utm`: Function to transform coordinates from WGS84 to UTM.
            - `utm_to_wgs84`: Function to transform coordinates from UTM to WGS84.

    Raises:
        ValueError: If the geometry is invalid, empty, or has no valid centroid.
    """
    # Ensure the input is valid
    if isinstance(geometry, list):
        if not all(isinstance(geom, (Point, LineString, Polygon)) for geom in geometry):
            raise HyPlanTypeError("All elements in the list must be Shapely geometries.")
    elif not isinstance(geometry, BaseGeometry):
        raise HyPlanTypeError("Input must be a Shapely geometry or a list of geometries.")

    # Calculate the geographic mean
    centroid = calculate_geographic_mean(geometry)
    lon, lat = centroid.x, centroid.y

    # Determine UTM CRS based on the geographic mean
    try:
        utm_crs = get_utm_crs(lon, lat)
    except ValueError as e:
        raise HyPlanValueError(f"Failed to determine UTM CRS for centroid ({lon}, {lat}): {e}") from e

    epsg = utm_crs.to_epsg()
    if epsg is None:
        raise HyPlanRuntimeError(
            f"UTM CRS for centroid ({lat:.6f}, {lon:.6f}) has no EPSG code."
        )
    wgs84_to_utm, utm_to_wgs84 = _utm_transformers_from_epsg(epsg)

    logger.debug(f"Generated UTM transformations for centroid ({lat:.6f}, {lon:.6f}).")
    return wgs84_to_utm, utm_to_wgs84


def transform_geometry(func: Callable[..., Any], geometry: BaseGeometry) -> BaseGeometry:
    """Apply a coordinate function to every vertex of a Shapely geometry.

    Drop-in replacement for ``shapely.ops.transform`` (deprecated in
    Shapely 2.2), vectorized via :func:`shapely.transform`.  ``func`` is
    called once with coordinate arrays, ``func(x, y)`` or ``func(x, y, z)``
    for 3D geometries, and must return arrays of the same shape — e.g.
    the transforms returned by :func:`get_utm_transforms`.

    Args:
        func: Coordinate function such as a pyproj ``Transformer.transform``.
        geometry: Geometry to transform.

    Returns:
        BaseGeometry: A new geometry of the same type and dimensionality.
    """
    def _apply(coords: np.ndarray[Any, np.dtype[Any]]) -> np.ndarray[Any, np.dtype[Any]]:
        # A single vertex goes in as plain floats: pyproj's scalar fast path
        # calls float() on its inputs, which NumPy >= 1.25 deprecates for
        # 1-element arrays.
        cols = [float(v) for v in coords[0]] if len(coords) == 1 else list(coords.T)
        return np.column_stack(func(*cols))

    return shapely.transform(geometry, _apply, include_z=geometry.has_z)

def haversine(
    lat1: float | np.ndarray[Any, np.dtype[Any]],
    lon1: float | np.ndarray[Any, np.dtype[Any]],
    lat2: float | np.ndarray[Any, np.dtype[Any]],
    lon2: float | np.ndarray[Any, np.dtype[Any]],
    radius: float = 6371e3,
) -> float | np.ndarray[Any, np.dtype[Any]]:
    """
    Calculate the haversine (great-circle) distance between two points.

    Accepts scalars or numpy arrays for any of the coordinate arguments,
    so it works both as a one-off distance and as a vectorized calculation
    over many candidate points (e.g. an array of airport latitudes against
    a single query point).

    Args:
        lat1: Latitude of the first point(s) in decimal degrees.
        lon1: Longitude of the first point(s) in decimal degrees.
        lat2: Latitude of the second point(s) in decimal degrees.
        lon2: Longitude of the second point(s) in decimal degrees.
        radius: Radius of the Earth in meters (default: 6371e3).

    Returns:
        Distance(s) in the same unit as ``radius``. Returns a scalar if all
        inputs are scalars, otherwise a numpy array broadcast to the inputs.
    """
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    delta_phi = np.radians(np.subtract(lat2, lat1))
    delta_lambda = np.radians(np.subtract(lon2, lon1))

    a = np.sin(delta_phi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return radius * c  # type: ignore[no-any-return]  # numpy arithmetic returns Any (haversine returns scalar OR ndarray depending on input shape)


def geodesic_midpoint(
    lat1: float, lon1: float, lat2: float, lon2: float,
) -> tuple[float, float]:
    """Geodesic midpoint of two points on the WGS-84 ellipsoid.

    Computes the point at half the geodesic distance from (lat1, lon1)
    along the initial bearing toward (lat2, lon2), via Vincenty.  This
    is the correct midpoint for any pair of points — unlike the naïve
    ``((lat1+lat2)/2, (lon1+lon2)/2)`` arithmetic mean, which fails
    across the antimeridian, near the poles, and accumulates error on
    long legs at high latitude.

    Args:
        lat1, lon1: First endpoint in decimal degrees.
        lat2, lon2: Second endpoint in decimal degrees.

    Returns:
        ``(mid_lat, mid_lon)`` in decimal degrees; longitude in [-180, 180].
    """
    import pymap3d.vincenty

    if lat1 == lat2 and lon1 == lon2:
        return float(lat1), float(lon1)

    dist_m, az_deg = pymap3d.vincenty.vdist(lat1, lon1, lat2, lon2)
    mid_lat, mid_lon = pymap3d.vincenty.vreckon(
        lat1, lon1, float(dist_m) / 2.0, float(az_deg),
    )
    return float(mid_lat), float(wrap_to_180(float(mid_lon)))


def random_points_in_polygon(polygon: Polygon, k: int) -> list[Point]:
    """
    Generate k points chosen uniformly at random inside a polygon.

    Uses Delaunay triangulation with area-weighted sampling to ensure
    uniform distribution across the polygon's interior.

    Args:
        polygon (Polygon): A Shapely Polygon to sample points from.
        k (int): Number of random points to generate.

    Returns:
        list[Point]: List of k Shapely Point objects inside the polygon.
    """
    areas = []
    transforms = []
    for t in triangulate(polygon):
        if not t.intersects(polygon):
            continue
        areas.append(t.area)
        (x0, y0), (x1, y1), (x2, y2), _ = t.exterior.coords
        transforms.append([x1 - x0, x2 - x0, y1 - y0, y2 - y0, x0, y0])
    points: list[Point] = []
    max_attempts = max(1000, 100 * k)
    attempts = 0
    while len(points) < k:
        if attempts >= max_attempts:
            raise HyPlanRuntimeError(
                f"random_points_in_polygon could not place {k} points inside "
                f"the polygon after {max_attempts} attempts"
            )
        for tri_transform in random.choices(transforms, weights=areas, k=k - len(points)):
            attempts += 1
            x, y = [random.random() for _ in range(2)]
            if x + y > 1:
                p = Point(1 - x, 1 - y)
            else:
                p = Point(x, y)
            candidate = affine_transform(p, tri_transform)
            if polygon.contains(candidate):
                points.append(candidate)
    return points




def minimum_rotated_rectangle(polygon: Polygon) -> Polygon:
    """
    Calculate the minimum rotated rectangle of a polygon in WGS84 coordinates.

    Args:
        polygon (Polygon): Input polygon in WGS84 coordinates. Must be valid.

    Returns:
        Polygon: The minimum rotated rectangle in WGS84 coordinates.
            Use :func:`rectangle_dimensions` to extract the centroid,
            orientation, and side lengths from the returned rectangle.

    Raises:
        ValueError: If the input polygon is invalid or processing fails.

    Notes:
        - The input polygon is transformed to UTM for accurate geometry calculations.
    """
    _validate_polygon(polygon)

    try:
        wgs84_to_utm, utm_to_wgs84 = get_utm_transforms(polygon)

        # Transform to UTM and calculate convex hull and minimum rotated rectangle.
        # shapely 2.1.x / GEOS 3.13's oriented_envelope emits a benign
        # "divide by zero" / "invalid value" RuntimeWarning from inside the
        # rotating-calipers algorithm even on perfectly valid inputs; the
        # returned geometry is still correct. Silence just that warning here.
        polygon_utm = transform_geometry(wgs84_to_utm, polygon).convex_hull
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"(divide by zero|invalid value) encountered in oriented_envelope",
                category=RuntimeWarning,
            )
            mrr = polygon_utm.minimum_rotated_rectangle

        # Transform results back to WGS84
        mrr_wgs84 = transform_geometry(utm_to_wgs84, mrr)

    except Exception as e:
        raise HyPlanValueError(f"Failed to calculate minimum rotated rectangle: {e}") from e

    return mrr_wgs84


def rotated_rectangle(polygon: Polygon, azimuth: float) -> Polygon:
    """
    Compute a rotated bounding rectangle around a Shapely polygon in WGS84 coordinates at a specified azimuth.

    Args:
        polygon (Polygon): Input polygon in WGS84 coordinates. Must be valid.
        azimuth (float): Desired azimuth for the bounding rectangle in degrees. Will be wrapped to [-180, 180].

    Returns:
        Polygon: The rotated bounding rectangle in WGS84 coordinates.

    Raises:
        ValueError: If the input polygon is invalid or if an error occurs during processing.

    Notes:
        - The input polygon is transformed to UTM for accurate geometry calculations.
        - The bounding rectangle is rotated to align with the specified azimuth.
        - The result is returned in WGS84 coordinates.
    """
    # Validate inputs
    _validate_polygon(polygon)

    try:
        # Transform polygon to UTM
        wgs84_to_utm, utm_to_wgs84 = get_utm_transforms(polygon)
        polygon_utm = transform_geometry(wgs84_to_utm, polygon).convex_hull

        # Perform rotation
        azimuth_radians = np.radians(azimuth)
        cx, cy = polygon_utm.centroid.x, polygon_utm.centroid.y
        xt, yt = polygon_utm.exterior.xy
        xt, yt = np.array(xt) - cx, np.array(yt) - cy

        # Rotate coordinates
        xr = xt * np.cos(azimuth_radians) - yt * np.sin(azimuth_radians)
        yr = xt * np.sin(azimuth_radians) + yt * np.cos(azimuth_radians)

        # Compute bounding box in rotated space
        minx_r: float
        miny_r: float
        maxx_r: float
        maxy_r: float
        minx_r, miny_r, maxx_r, maxy_r = np.min(xr), np.min(yr), np.max(xr), np.max(yr)
        xbound_r = np.array([minx_r, minx_r, maxx_r, maxx_r, minx_r])
        ybound_r = np.array([miny_r, maxy_r, maxy_r, miny_r, miny_r])

        # Rotate bounding box back to original space
        xbound = (xbound_r * np.cos(-azimuth_radians) - ybound_r * np.sin(-azimuth_radians)) + cx
        ybound = (xbound_r * np.sin(-azimuth_radians) + ybound_r * np.cos(-azimuth_radians)) + cy

        # Create rotated bounding box
        rotated_bbox_utm = Polygon(zip(xbound, ybound, strict=False))
        rotated_bbox_wgs84 = transform_geometry(utm_to_wgs84, rotated_bbox_utm)

    except Exception as e:
        raise HyPlanValueError(f"Failed to compute rotated bounding rectangle: {e}") from e

    return rotated_bbox_wgs84


def rectangle_dimensions(
    rectangle: Polygon, azimuth: float | None = None
) -> tuple[float, float, float, float, float]:
    """Extract centroid, length, width and orientation from a rotated rectangle.

    Given a 4-sided polygon (e.g. the output of :func:`minimum_rotated_rectangle`
    or :func:`rotated_rectangle`), this returns the centroid, the orientation
    in degrees, and the lengths of the long and short edges in meters.

    If ``azimuth`` is ``None``, the rectangle's orientation is taken from the
    longer edge. If ``azimuth`` is supplied, ``length_m`` is the side most
    aligned with that azimuth and ``width_m`` is the perpendicular side; the
    returned orientation is still wrapped to ``[-180, 180]``.

    Args:
        rectangle: A Shapely Polygon assumed to be a (rotated) rectangle in
            WGS84 coordinates.
        azimuth: Optional preferred orientation in degrees from true north.

    Returns:
        Tuple ``(lat0, lon0, azimuth, length_m, width_m)``.
    """
    lon0, lat0 = rectangle.centroid.coords[0]
    lons, lats = list(rectangle.exterior.coords.xy)

    length1, az1 = vdist(lats[0], lons[0], lats[1], lons[1])
    length2, az2 = vdist(lats[1], lons[1], lats[2], lons[2])

    if azimuth is None:
        if length1 >= length2:
            azimuth = float(wrap_to_180(az1))
            length_m, width_m = float(length1), float(length2)
        else:
            azimuth = float(wrap_to_180(az2))
            length_m, width_m = float(length2), float(length1)
    else:
        az1_diff = abs(float(wrap_to_180(float(az1) - azimuth)))
        az2_diff = abs(float(wrap_to_180(float(az2) - azimuth)))
        if az1_diff <= az2_diff:
            length_m, width_m = float(length1), float(length2)
        else:
            length_m, width_m = float(length2), float(length1)
        azimuth = float(wrap_to_180(azimuth))

    return float(lat0), float(lon0), float(azimuth), length_m, width_m


def translate_polygon(polygon: Polygon, distance: float, azimuth: float) -> Polygon:
    """
    Translate a Shapely polygon by ``distance`` along the given compass azimuth.

    Operates in the polygon's native coordinate frame — the offset is applied
    as ``(dx, dy) = (distance·sin(az), distance·cos(az))`` where ``+y`` is
    interpreted as grid-north and ``+x`` as grid-east.  This is only
    meaningful for polygons in a **projected CRS** (e.g. UTM) where coordinate
    axes are nominally aligned with north/east and units match ``distance``.
    The caller is responsible for projection; passing a WGS84 polygon will
    translate it by ``distance`` *degrees of lat/lon*, not metres, which is
    almost never what you want.

    Args:
        polygon (Polygon): The input Shapely polygon, in a projected CRS.
        distance (float): Translation distance in the polygon's coordinate
            units (typically metres).
        azimuth (float): Translation direction in degrees, measured clockwise
            from grid-north.

    Returns:
        Polygon: The translated Shapely polygon in the same CRS as the input.
    """

    # Convert the angle to radians
    azimuth_radians = np.radians(azimuth)

    # Calculate the x and y offsets
    x_offset = distance * np.sin(azimuth_radians)
    y_offset = distance * np.cos(azimuth_radians)

    # Translate the polygon
    return translate(polygon, xoff=x_offset, yoff=y_offset)



def buffer_polygon_along_azimuth(
    polygon: Polygon,
    along_track_distance: float | Quantity,
    across_track_distance: float | Quantity,
    azimuth: float,
) -> Polygon:
    """
    Expand a polygon along and across a flight azimuth.

    Translates the polygon by ``along_track_distance`` in both the azimuth
    direction and its opposite, unions the results with the original, then
    repeats across-track (azimuth ± 90°) with ``across_track_distance``.

    Args:
        polygon (Polygon): The input Shapely polygon to be buffered in WGS84
            coordinates. Must be valid.
        along_track_distance (Union[float, ureg.Quantity]): Distance to expand
            along the azimuth direction. Plain numbers are interpreted as
            meters; Quantities must have length units. Must be positive.
        across_track_distance (Union[float, ureg.Quantity]): Distance to expand
            perpendicular to the azimuth. Plain numbers are interpreted as
            meters; Quantities must have length units. Must be positive.
        azimuth (float): Translation direction in degrees, measured clockwise
            from north. Will be wrapped to [-180, 180].

    Returns:
        Polygon: The union of the translated polygons in WGS84 coordinates.

    Raises:
        ValueError: If the input polygon is invalid or if a distance is not a
            valid positive length.

    Notes:
        - The input polygon is transformed to UTM for accurate geometry calculations.
    """
    # Validate inputs
    _validate_polygon(polygon)

    def _to_meters(key: str, value: float | Quantity) -> float:
        if isinstance(value, Quantity):
            if not value.check("[length]"):
                raise HyPlanValueError(
                    f"Invalid unit for '{key}': Expected a length unit. Got {value.dimensionality}."
                )
            value = value.m_as("meter")
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise HyPlanValueError(
                f"Invalid type for '{key}': Expected float (meters) or ureg.Quantity. Got {type(value)}."
            )
        value_m = float(value)
        if value_m <= 0:
            raise HyPlanValueError(f"Invalid value for '{key}': {value_m}. Distance must be greater than 0.")
        return value_m

    along_track_m = _to_meters('along_track_distance', along_track_distance)
    across_track_m = _to_meters('across_track_distance', across_track_distance)

    azimuth = float(wrap_to_180(azimuth))

    try:
        # Transform to UTM
        wgs84_to_utm, utm_to_wgs84 = get_utm_transforms(polygon)
        polygon_utm = transform_geometry(wgs84_to_utm, polygon)

        translated_polygon_1 = translate_polygon(polygon_utm, along_track_m, azimuth)
        translated_polygon_2 = translate_polygon(polygon_utm, along_track_m, azimuth-180)

        polygon_utm_translated = unary_union([translated_polygon_1, translated_polygon_2, polygon_utm])

        # Translate in both directions
        translated_polygon_1 = translate_polygon(polygon_utm_translated, across_track_m, azimuth+90)
        translated_polygon_2 = translate_polygon(polygon_utm_translated, across_track_m, azimuth-90)

        # Compute the union of the translated polygons
        polygon_utm = unary_union([translated_polygon_1, translated_polygon_2, polygon_utm_translated])

        buffered_polygon_wgs84 = transform_geometry(utm_to_wgs84, polygon_utm)

    except Exception as e:
        raise HyPlanValueError(f"Failed to buffer polygon along azimuth: {e}") from e

    return buffered_polygon_wgs84

def process_linestring(linestring: LineString) -> tuple[
    np.ndarray[Any, np.dtype[Any]],
    np.ndarray[Any, np.dtype[Any]],
    np.ndarray[Any, np.dtype[Any]],
    np.ndarray[Any, np.dtype[Any]],
]:
    """
    Process a LineString containing WGS84 coordinates to compute latitudes, longitudes,
    azimuths, and cumulative along-track distances.

    Parameters:
        linestring (LineString): A shapely LineString containing WGS84 coordinates.

    Returns:
        tuple: A tuple[Any, ...] containing:
            - numpy.ndarray: Latitudes of the track points.
            - numpy.ndarray: Longitudes of the track points.
            - numpy.ndarray: Azimuths between consecutive points.
            - numpy.ndarray: Cumulative along-track distances in meters.
    """
    if not isinstance(linestring, LineString):
        raise HyPlanValueError("Input must be a LineString object.")

    # Extract coordinates
    coordinates = np.array(linestring.coords)
    track_lat = coordinates[:, 1]
    track_lon = coordinates[:, 0]

    # Wrap longitude to the range [-180, 180]
    track_lon = (track_lon + 180) % 360 - 180

    # Calculate azimuths and distances between consecutive track points
    # (vectorized vdist over all consecutive pairs, plus one reverse-azimuth
    # call for the final point to match array sizes)
    if len(track_lat) > 1:
        seg_distances, seg_azimuths = vdist(
            track_lat[:-1], track_lon[:-1], track_lat[1:], track_lon[1:]
        )
        _, reverse_az = vdist(
            track_lat[-1], track_lon[-1], track_lat[-2], track_lon[-2]
        )
        azimuths = np.append(
            np.atleast_1d(seg_azimuths).astype(float),
            (float(reverse_az) + 180.0) % 360.0,
        )
        distances = np.atleast_1d(seg_distances).astype(float)
    else:
        azimuths = np.array([0.0])  # Single point, azimuth is undefined
        distances = np.array([])

    # Compute cumulative along-track distances
    along_track_distance = np.insert(np.cumsum(distances), 0, 0)

    return (
        np.array(track_lat),
        np.array(track_lon),
        np.array(azimuths),
        along_track_distance,
    )


# ---------------------------------------------------------------------------
# Magnetic declination
# ---------------------------------------------------------------------------

def magnetic_declination(lat: float, lon: float, alt_m: float = 0,
                         date: datetime.date | None = None) -> float:
    """Return magnetic declination in degrees (positive = east).

    Uses the optional ``geomag`` library (WMM model). ``geomag`` is not on
    conda-forge, so it is an optional dependency — install it via
    ``pip install hyplan[mag]`` (or ``pip install geomag``) when magnetic
    headings are required.

    Args:
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        alt_m: Altitude in meters above WGS-84 ellipsoid (default 0).
        date: Date for the calculation (default today).

    Returns:
        Declination in degrees, positive east.  Note that
        ``magnetic = true − declination``; prefer :func:`true_to_magnetic`
        over manual arithmetic.
    """
    try:
        import geomag
    except ImportError as e:
        raise HyPlanRuntimeError(
            "magnetic_declination requires the optional 'geomag' package. "
            "Install it with: pip install hyplan[mag]"
        ) from e
    if date is None:
        date = datetime.date.today()
    return float(geomag.declination(lat, lon, alt_m / 1000.0, date))


def true_to_magnetic(heading: float, declination: float) -> float:
    """Convert true heading to magnetic heading.

    ``magnetic = (360 + true - declination) % 360``

    Args:
        heading: True heading in degrees.
        declination: Magnetic declination in degrees (positive = east).

    Returns:
        Magnetic heading in degrees [0, 360).
    """
    return (360.0 + heading - declination) % 360.0


# ---------------------------------------------------------------------------
# Coordinate formatting helpers  (MovingLines-compatible)
# ---------------------------------------------------------------------------

def _split_deg_minutes(val: float, ndigits: int) -> tuple[int, float]:
    """Split a non-negative decimal degree value into whole degrees and
    decimal minutes, rounding minutes to ``ndigits`` and carrying a
    rounded ``60.0`` into the degrees."""
    deg = int(val)
    minutes = round((val - deg) * 60.0, ndigits)
    if minutes >= 60.0:
        minutes -= 60.0
        deg += 1
    return deg, minutes


def dd_to_ddm(lat: float, lon: float) -> tuple[str, str]:
    """Decimal degrees → ``'DD MM.MM'`` (e.g. ``'37 24.21'``, ``'-122 03.45'``).

    This is the MovingLines ``'DD MM'`` / ``pilot_format`` style.
    """
    def _fmt(val: float, is_lon: bool = False) -> str:
        sign = -1 if val < 0 else 1
        val = abs(val)
        deg, minutes = _split_deg_minutes(val, ndigits=2)
        prefix = "-" if sign < 0 else ""
        if is_lon:
            return f"{prefix}{deg:03d} {minutes:05.2f}"
        return f"{prefix}{deg:02d} {minutes:05.2f}"

    return _fmt(lat, False), _fmt(lon, True)


def dd_to_ddms(lat: float, lon: float) -> tuple[str, str]:
    """Decimal degrees → ``'DD MM SS.S'`` (e.g. ``'37 24 12.5'``)."""
    def _fmt(val: float, is_lon: bool = False) -> str:
        sign = -1 if val < 0 else 1
        val = abs(val)
        deg = int(val)
        rem = (val - deg) * 60.0
        minutes = int(rem)
        sec = round((rem - minutes) * 60.0, 1)
        if sec >= 60.0:
            sec -= 60.0
            minutes += 1
        if minutes >= 60:
            minutes -= 60
            deg += 1
        prefix = "-" if sign < 0 else ""
        if is_lon:
            return f"{prefix}{deg:03d} {minutes:02d} {sec:04.1f}"
        return f"{prefix}{deg:02d} {minutes:02d} {sec:04.1f}"

    return _fmt(lat, False), _fmt(lon, True)


def dd_to_nddmm(lat: float, lon: float) -> tuple[str, str]:
    """Decimal degrees → ``'N37 24.21'`` / ``'W122 03.45'`` (Honeywell FMS style)."""
    def _fmt_lat(val: float) -> str:
        hemi = "N" if val >= 0 else "S"
        deg, minutes = _split_deg_minutes(abs(val), ndigits=2)
        return f"{hemi}{deg:02d} {minutes:05.2f}"

    def _fmt_lon(val: float) -> str:
        hemi = "E" if val >= 0 else "W"
        deg, minutes = _split_deg_minutes(abs(val), ndigits=2)
        return f"{hemi}{deg:03d} {minutes:05.2f}"

    return _fmt_lat(lat), _fmt_lon(lon)


def dd_to_foreflight_oneline(lat: float, lon: float) -> str:
    """Decimal degrees → ``'N3724.210/W12203.450'`` (ForeFlight one-liner)."""
    def _fmt_lat(val: float) -> str:
        hemi = "N" if val >= 0 else "S"
        deg, minutes = _split_deg_minutes(abs(val), ndigits=3)
        return f"{hemi}{deg:02d}{minutes:06.3f}"

    def _fmt_lon(val: float) -> str:
        hemi = "E" if val >= 0 else "W"
        deg, minutes = _split_deg_minutes(abs(val), ndigits=3)
        return f"{hemi}{deg:03d}{minutes:06.3f}"

    return f"{_fmt_lat(lat)}/{_fmt_lon(lon)}"
