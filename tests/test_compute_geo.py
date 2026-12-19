"""Tests for tseda.compute.geo."""

import numpy as np
import pytest

from tseda.compute import lonlat_to_mercator, mercator_extent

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


def test_the_extent_holds_the_points_with_a_margin():
    x_range, y_range = mercator_extent(
        [0.0, 1_000_000.0], [0.0, 500_000.0], margin=0.1
    )
    assert x_range == pytest.approx((-100_000.0, 1_100_000.0))
    assert y_range == pytest.approx((-50_000.0, 550_000.0))


def test_the_extent_is_at_least_the_minimum_span_wide():
    x_range, y_range = mercator_extent([5.0, 5.0], [7.0, 7.0], min_span=1000.0)
    assert x_range == pytest.approx((-495.0, 505.0))
    assert y_range == pytest.approx((-493.0, 507.0))


def test_the_extent_skips_points_without_both_coordinates():
    x_range, y_range = mercator_extent(
        [0.0, np.nan, 1e9], [0.0, 1.0, np.nan], min_span=10.0
    )
    assert x_range == pytest.approx((-5.0, 5.0))
    assert y_range == pytest.approx((-5.0, 5.0))


@pytest.mark.parametrize("values", [[], [np.nan, np.nan]])
def test_there_is_no_extent_without_points(values):
    assert mercator_extent(values, values) is None


def test_the_extent_needs_equally_long_coordinates():
    with pytest.raises(ValueError, match="same length"):
        mercator_extent([1.0, 2.0], [1.0])


@pytest.mark.parametrize("margin", [-0.2, np.nan, np.inf])
def test_the_extent_refuses_a_margin_that_is_not_finite_and_positive(margin):
    with pytest.raises(ValueError, match="margin"):
        mercator_extent([0.0, 1000.0], [0.0, 1000.0], margin=margin)


@pytest.mark.parametrize("min_span", [0.0, -1.0, np.nan, np.inf])
def test_the_extent_refuses_a_minimum_span_that_is_not_finite_and_positive(
    min_span,
):
    with pytest.raises(ValueError, match="min_span"):
        mercator_extent([0.0, 1000.0], [0.0, 1000.0], min_span=min_span)


def test_a_margin_of_zero_fits_the_points_exactly():
    x_range, y_range = mercator_extent(
        [0.0, 1000.0], [0.0, 500.0], margin=0.0, min_span=10.0
    )
    assert x_range == (0.0, 1000.0)
    assert y_range == (0.0, 500.0)
