"""Ground elevation along a flight, from small map tiles.

Good to about a kilometer: enough to draw the ground under a flight, but not
to check clearance.  For that use ``check_terrain=True`` in
:func:`~hyplan.planning.validate_flight_plan`.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import requests

from ..terrain.io import get_cache_root

logger = logging.getLogger(__name__)

_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
_SIZE = 256
_MAX_TILES = 60
CREDIT = "Ground: Terrain Tiles on AWS"


@lru_cache(maxsize=256)
def _tile(z: int, x: int, y: int) -> npt.NDArray[np.float32]:
    """Elevations in meters; raises OSError if it cannot be had."""
    from PIL import Image

    path = Path(get_cache_root()) / "terrarium" / f"{z}_{x}_{y}.png"
    if not path.exists():
        response = requests.get(_URL.format(z=z, x=x, y=y), timeout=20)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{id(response)}.part")
        part.write_bytes(response.content)
        part.replace(path)
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    meters: npt.NDArray[np.float32] = rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0
    return meters


def elevations(lat: Any, lon: Any) -> npt.NDArray[np.float64]:
    """Ground elevation in feet at each position; NaN where not available.

    Sea floor counts as sea level.
    """
    lat = np.clip(np.asarray(lat, dtype=float), -85.0, 85.0)
    lon = (np.asarray(lon, dtype=float) + 180.0) % 360.0 - 180.0
    for z in range(9, 2, -1):
        n = 2 ** z
        x = (lon + 180.0) / 360.0 * n
        y = (1.0 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2.0 * n
        tiles = {(int(i), int(j)) for i, j in zip(x % n, y, strict=True)}
        if len(tiles) <= _MAX_TILES:
            break

    def fetch(tile: tuple[int, int]) -> npt.NDArray[np.float32] | None:
        try:
            return _tile(z, *tile)
        except (OSError, requests.RequestException) as e:
            logger.info("No elevation tile %s/%s: %s", z, tile, e)
            return None

    with ThreadPoolExecutor(8) as pool:
        loaded = dict(zip(tiles, pool.map(fetch, tiles), strict=True))
    out = np.full(len(lat), np.nan)
    for k, (i, j) in enumerate(zip(x % n, y, strict=True)):
        data = loaded[int(i), int(j)]
        if data is not None:
            out[k] = max(0.0, float(data[int((j % 1) * _SIZE), int((i % 1) * _SIZE)])) / 0.3048
    return out
