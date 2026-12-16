"""Tests for tseda.compute.geo."""

import numpy as np
import pytest

from tseda.compute import lonlat_to_mercator

# Reference values from `geopandas` (EPSG:4326 to EPSG:3857).
LONLAT = [(0, 0), (180, 0), (-180, 0), (10.5, 60), (-73.9, 40.7)]
EXPECTED = [
    (0.0, 0.0),
    (20037508.342789244, 0.0),
    (-20037508.342789244, 0.0),
    (1168854.6533293726, 8399737.889818357),
    (-8226510.369622918, 4968191.930188205),
]


def test_matches_the_reference_projection():
    lon, lat = zip(*LONLAT, strict=True)
    x, y = lonlat_to_mercator(lon, lat)
    np.testing.assert_allclose(x, [e[0] for e in EXPECTED], atol=1e-6)
    np.testing.assert_allclose(y, [e[1] for e in EXPECTED], atol=1e-6)


def test_missing_and_unprojectable_positions_are_nan():
    x, y = lonlat_to_mercator(
        [1.0, np.nan, 3.0, 4.0, 5.0], [2.0, 2.0, np.nan, 90.0, -89.0]
    )
    assert np.isfinite(x[0])
    assert np.isfinite(y[0])
    assert np.isnan(x[1])  # missing longitude
    assert np.isnan(y[2])  # missing latitude
    assert np.isnan(y[3])  # north of the projection
    assert np.isnan(y[4])  # south of the projection


def test_empty_input():
    x, y = lonlat_to_mercator([], [])
    assert x.shape == y.shape == (0,)


def test_lengths_must_match():
    with pytest.raises(ValueError, match="same length"):
        lonlat_to_mercator([1.0, 2.0], [1.0])
