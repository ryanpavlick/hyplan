"""Elevation sampling, min/max queries, along-track profiles, and aspect."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from shapely.geometry import Polygon, box

from ..exceptions import HyPlanValueError
from ..geometry import process_linestring
from ._demgrid import DEMGrid
from .io import generate_demfile, load_dem

logger = logging.getLogger(__name__)


def get_elevations(lats: np.ndarray[Any, np.dtype[Any]], lons: np.ndarray[Any, np.dtype[Any]], dem_file: str) -> np.ndarray[Any, np.dtype[Any]]:
    """
    Extract elevation values for given latitudes and longitudes from a DEM file.

    Reads the entire raster band once and indexes it in bulk, rather than
    querying pixel-by-pixel. The raster is cached per ``(path, mtime)`` so
    repeated calls against the same DEM (the common case in flight planning)
    pay the read cost only once.
    """
    dem = load_dem(dem_file)
    return get_elevations_from_grid(lats, lons, dem)


def get_elevations_from_grid(
    lats: np.ndarray[Any, np.dtype[Any]], lons: np.ndarray[Any, np.dtype[Any]], dem: DEMGrid
) -> np.ndarray[Any, np.dtype[Any]]:
    """Extract elevation values from a :class:`DEMGrid` (no file I/O)."""
    gt = dem.geotransform
    raster = dem.array

    # The geotransform origin is the top-left pixel *corner*, so the pixel
    # containing a point is found with floor(), not round().
    xs = np.floor((lons - gt[0]) / gt[1]).astype(int)
    ys = np.floor((lats - gt[3]) / gt[5]).astype(int)

    out_of_bounds = (xs < 0) | (xs >= raster.shape[1]) | (ys < 0) | (ys >= raster.shape[0])
    if np.any(out_of_bounds):
        n_oob = int(out_of_bounds.sum())
        logger.warning(
            f"{n_oob} query point(s) fall outside the DEM extent. "
            "Edge pixel elevations will be used for these points."
        )

    xs = np.clip(xs, 0, raster.shape[1] - 1)
    ys = np.clip(ys, 0, raster.shape[0] - 1)

    return raster[ys, xs]  # type: ignore[no-any-return]  # numpy fancy-indexing returns Any


def get_min_max_elevations(
    dem_file: str, polygon: Polygon | None = None
) -> tuple[float, float]:
    """
    Get the minimum and maximum elevation values from a DEM file.

    Args:
        dem_file (str): Path to the DEM file.
        polygon: Optional area of interest (WGS84 lon/lat).  When given, only
            pixels touching the polygon are considered and no-data pixels are
            ignored.  By default the whole raster is used, which for
            auto-downloaded DEMs means complete 1-degree tiles.

    Returns:
        Tuple[float, float]: (min_elevation, max_elevation).

    Raises:
        HyPlanValueError: If ``polygon`` contains no valid DEM pixels.
    """
    dem = load_dem(dem_file)
    if polygon is None:
        return dem.raster_min, dem.raster_max

    values = np.empty(0)
    if polygon.intersects(box(*dem.bounds)):
        # Window the raster to the polygon's bounds before masking, so a small
        # area in a multi-tile DEM stays cheap.
        gt = dem.geotransform
        west, south, east, north = polygon.bounds
        n_rows, n_cols = dem.shape
        col0 = max(0, int(np.floor((west - gt[0]) / gt[1])))
        col1 = min(n_cols, int(np.floor((east - gt[0]) / gt[1])) + 1)
        row0 = max(0, int(np.floor((north - gt[3]) / gt[5])))
        row1 = min(n_rows, int(np.floor((south - gt[3]) / gt[5])) + 1)
        if row1 > row0 and col1 > col0:
            window = dem.array[row0:row1, col0:col1]
            inside = geometry_mask(
                [polygon],
                out_shape=window.shape,
                transform=Affine.from_gdal(
                    gt[0] + col0 * gt[1] + row0 * gt[2], gt[1], gt[2],
                    gt[3] + col0 * gt[4] + row0 * gt[5], gt[4], gt[5],
                ),
                all_touched=True,
                invert=True,
            )
            values = window[inside].astype(float)
            if dem.nodata is not None:
                values = values[values != dem.nodata]
            values = values[np.isfinite(values)]
    if values.size == 0:
        raise HyPlanValueError("The DEM has no valid elevations inside the polygon.")
    return float(values.min()), float(values.max())


def terrain_elevation_along_track(flight_line: Any, dem_file: str,
                                   precision: float = 100.0) -> dict[Any, Any]:
    """Min, mean, and max terrain elevation (m MSL) along a flight line's nadir track.

    Samples the DEM at evenly-spaced points along the flight line and returns
    summary statistics useful for Mode 3 per-line altitude planning.

    Args:
        flight_line: A FlightLine object with a ``track(precision)`` method.
        dem_file: Path to a DEM GeoTIFF covering the flight line.
        precision: Along-track sampling interval in meters. Default 100 m.

    Returns:
        Dict with keys ``"min"``, ``"mean"``, and ``"max"`` (all in meters MSL).
    """
    lats, lons, *_ = process_linestring(flight_line.track(precision=precision))
    elevations: np.ndarray[Any, np.dtype[Any]] = get_elevations(lats, lons, dem_file).astype(float)
    return {
        "min": float(np.nanmin(elevations)),
        "mean": float(np.nanmean(elevations)),
        "max": float(np.nanmax(elevations)),
    }


def terrain_aspect_azimuth(polygon: Any, dem_file: str | None = None) -> float:
    """Dominant terrain gradient direction (degrees from north) for a polygon.

    Computes the dominant downslope azimuth from the DEM gradient over the
    polygon area.  To minimise altitude variation along each flight line
    (as recommended by Zhao et al. 2021 for Mode 3), orient flight lines
    *perpendicular* to the returned azimuth::

        flight_azimuth = (terrain_aspect_azimuth(polygon) + 90) % 360

    Args:
        polygon: Shapely Polygon defining the survey area (WGS84 lon/lat).
        dem_file: Path to a DEM GeoTIFF.  If ``None``, one is downloaded and
            cached from the Copernicus GLO-30 archive.

    Returns:
        Dominant downslope azimuth in degrees clockwise from true north
        (range 0-360).
    """
    if dem_file is None:
        coords = np.array(polygon.exterior.coords)
        lons_poly = coords[:, 0]
        lats_poly = coords[:, 1]
        dem_file = generate_demfile(lats_poly, lons_poly)

    dem = load_dem(dem_file)
    elevations: np.ndarray[Any, np.dtype[Any]] = dem.array.astype(float)
    gt = dem.geotransform

    # np.gradient returns (d/d_row, d/d_col).  In a north-up GeoTIFF rows
    # increase southward, so the north component is the *negative* row gradient.
    # Convert the per-pixel gradients to a common metric scale: a degree of
    # longitude spans cos(lat) times the distance of a degree of latitude,
    # so the east-west gradient must be divided by cos(lat) per row.
    dy, dx = np.gradient(elevations)
    row_lats = gt[3] + (np.arange(elevations.shape[0]) + 0.5) * gt[5]
    cos_lat = np.cos(np.radians(row_lats))[:, np.newaxis]
    north_component = -dy / abs(gt[5])              # positive = rising northward
    east_component = dx / (abs(gt[1]) * cos_lat)    # positive = rising eastward

    # Aspect: direction of steepest ascent, clockwise from north.
    aspect = np.degrees(np.arctan2(east_component, north_component))
    downslope = (aspect + 180.0) % 360.0  # reverse to get downslope direction

    # Circular mean, ignoring flat pixels (lowest quartile of gradient magnitude)
    magnitude = np.sqrt(north_component ** 2 + east_component ** 2)
    threshold = np.percentile(magnitude, 25)
    significant = magnitude > threshold

    downslope_rad = np.radians(downslope[significant])
    mean_sin = float(np.nanmean(np.sin(downslope_rad)))
    mean_cos = float(np.nanmean(np.cos(downslope_rad)))
    return float(np.degrees(np.arctan2(mean_sin, mean_cos)) % 360.0)
