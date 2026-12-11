"""Geographic coordinates."""

from collections.abc import Sequence

import numpy as np

EARTH_RADIUS = 6378137.0
"""Radius of the sphere of the Web Mercator projection, in metres."""

MAX_LATITUDE = 85.0511287798
"""Largest latitude, in degrees, that Web Mercator can show."""


def lonlat_to_mercator(
    longitude: Sequence[float] | np.ndarray,
    latitude: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert longitude and latitude to Web Mercator coordinates.

    Web Mercator (EPSG:3857) is the projection of the usual map tiles.

    Args:
        longitude: Longitudes in degrees east.
        latitude: Latitudes in degrees north, same length as `longitude`.

    Returns:
        The x and y coordinates in metres, as two float arrays of the
        same length. A position that is missing (NaN), or whose latitude
        is beyond +/-85.05 degrees where the projection ends, gives NaN.

    Raises:
        ValueError: If `longitude` and `latitude` differ in length.

    Examples:
        >>> x, y = lonlat_to_mercator([0.0, 180.0], [0.0, 0.0])
        >>> x.round().tolist(), y.tolist()
        ([0.0, 20037508.0], [0.0, 0.0])
        >>> x, y = lonlat_to_mercator([10.0], [90.0])
        >>> bool(np.isnan(y[0]))
        True
    """
    lon = np.asarray(longitude, dtype=float)
    lat = np.asarray(latitude, dtype=float)
    if lon.shape != lat.shape:
        raise ValueError(
            "longitude and latitude must have the same length; got "
            f"{lon.shape} and {lat.shape}"
        )
    with np.errstate(invalid="ignore", divide="ignore"):
        usable = np.abs(lat) <= MAX_LATITUDE
        lat = np.where(usable, lat, np.nan)
        x = EARTH_RADIUS * np.radians(lon)
        y = EARTH_RADIUS * np.arctanh(np.sin(np.radians(lat)))
    return x, y
