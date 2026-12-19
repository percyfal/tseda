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


def mercator_extent(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    margin: float = 0.1,
    min_span: float = 100_000.0,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Return the x and y ranges of a map that shows all the points.

    Args:
        x: Web Mercator x coordinates in metres.
        y: Web Mercator y coordinates in metres, same length as `x`.
        margin: Space added on each side of the points, as a fraction of
            the span of the points on that axis.
        min_span: Smallest width and height of the ranges in metres, so
            that one point, or points on top of each other, are not
            zoomed in to a single spot. The default is 100 km.

    Returns:
        The pair `((x_min, x_max), (y_min, y_max))`, or `None` if no point
        has both coordinates (NaN counts as missing).

    Raises:
        ValueError: If `x` and `y` differ in length, if `margin` is
            negative or not finite, or if `min_span` is not a finite
            positive number.

    Examples:
        >>> extent = mercator_extent([0.0, 1000.0], [0.0, 400.0])
        >>> extent[0]
        (-49500.0, 50500.0)
        >>> mercator_extent([float("nan")], [1.0]) is None
        True
    """
    if not (np.isfinite(margin) and margin >= 0):
        raise ValueError(f"margin must be finite and not negative: {margin}")
    if not (np.isfinite(min_span) and min_span > 0):
        raise ValueError(f"min_span must be finite and positive: {min_span}")
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if x_values.shape != y_values.shape:
        raise ValueError(
            "x and y must have the same length; got "
            f"{x_values.shape} and {y_values.shape}"
        )
    usable = np.isfinite(x_values) & np.isfinite(y_values)
    if not usable.any():
        return None
    return (
        _padded_range(x_values[usable], margin, min_span),
        _padded_range(y_values[usable], margin, min_span),
    )


def _padded_range(
    values: np.ndarray, margin: float, min_span: float
) -> tuple[float, float]:
    """Return the range of `values` with a margin, at least `min_span` wide."""
    low, high = float(values.min()), float(values.max())
    span = max((high - low) * (1 + 2 * margin), min_span)
    middle = (low + high) / 2
    return middle - span / 2, middle + span / 2
