"""Tests for the map page."""

import numpy as np
import pandas as pd
import pytest

from tseda.compute import lonlat_to_mercator
from tseda.vpages.map import GeoMap, tiles_options
from tseda.widgets import SampleMap


@pytest.fixture
def geomap(ds):
    return GeoMap(datastore=ds)


def test_map_draws_the_selected_individuals_by_id(ds, geomap):
    inds = ds.individuals_table.data.rx.value
    widget = geomap.__panel__()
    assert isinstance(widget, SampleMap)
    assert widget.data.index.tolist() == inds.index[inds.selected].tolist()


def test_map_points_are_the_projected_locations(ds, geomap):
    inds = ds.individuals_table.data.rx.value
    points = geomap.points()
    x, y = lonlat_to_mercator(
        inds.loc[points.index].longitude, inds.loc[points.index].latitude
    )
    np.testing.assert_allclose(points.x, x)
    np.testing.assert_allclose(points.y, y)


def test_map_colours_follow_the_sample_sets(ds, geomap):
    inds = ds.individuals_table.data.rx.value
    table = ds.sample_sets_table.data.rx.value
    points = geomap.points()
    expected = table.color[inds.loc[points.index].sample_set_id].tolist()
    assert points.color.tolist() == expected


def test_unselected_individuals_are_not_on_the_map(ds, geomap):
    inds = ds.individuals_table.data.rx.value
    inds.loc[inds.index[:3], "selected"] = False
    assert not set(inds.index[:3]) & set(geomap.points().index)


def test_map_details_are_aligned_with_the_points(ds, geomap):
    # Leave out the first individuals so that ids differ from positions.
    inds = ds.individuals_table.data.rx.value
    inds.loc[inds.index[:3], "selected"] = False
    points = geomap.points()
    details = geomap.details(points)
    expected = inds.loc[points.index, ["name", "population", "sample_set_id"]]
    pd.testing.assert_frame_equal(details, expected)
    # The rows are individuals, not positions: ids and names differ.
    assert details.index.tolist() != list(range(len(details)))


def test_map_uses_the_chosen_tiles(ds, geomap):
    geomap.tiles_selector = "WorldImagery"
    assert geomap.__panel__().tiles == tiles_options["WorldImagery"]
