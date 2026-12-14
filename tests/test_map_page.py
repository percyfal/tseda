"""Tests for the map page."""

import numpy as np
import pandas as pd
import pytest

from tseda import datastore
from tseda.compute import lonlat_to_mercator
from tseda.selection import NO_COLOR, Highlight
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
    for individual in range(3):
        ds.selection.override(individual, False)
    assert not {0, 1, 2} & set(geomap.points().index)


def test_map_details_are_aligned_with_the_points(ds, geomap):
    # Leave out the first individuals so that ids differ from positions.
    for individual in range(3):
        ds.selection.override(individual, False)
    inds = ds.selection.individuals
    points = geomap.points()
    details = geomap.details(points)
    expected = inds.loc[points.index, ["name", "population", "sample_set_id"]]
    pd.testing.assert_frame_equal(details, expected)
    # The rows are individuals, not positions: ids and names differ.
    assert details.index.tolist() != list(range(len(details)))


def make_store():
    """Return a store with an individual (3) in a set without a row."""
    individuals = pd.DataFrame(
        {
            "id": range(4),
            "nodes": [[0, 1], [2, 3], [4, 5], [6, 7]],
            "population": [0, 1, 1, -1],
            "sample_set_id": [0, 1, 1, -1],
            "selected": [True] * 4,
            "longitude": [10.0, 11.0, None, 12.0],
            "latitude": [50.0, 51.0, None, 52.0],
            "name": [f"ind{i}" for i in range(4)],
        }
    )
    sample_sets = pd.DataFrame(
        {
            "sample_set_id": [0, 1],
            "name": ["A", "B"],
            "color": ["#aa0000", "#00aa00"],
            "predefined": [True, True],
        }
    )
    sample_sets_table = datastore.SampleSetsTable(table=sample_sets)
    individuals_table = datastore.IndividualsTable(
        table=individuals, sample_sets_table=sample_sets_table
    )
    return datastore.DataStore(
        tsm=None,
        individuals_table=individuals_table,
        sample_sets_table=sample_sets_table,
    )


def test_an_individual_in_a_set_without_a_row_is_drawn_in_grey():
    store = make_store()
    points = GeoMap(datastore=store).points()
    assert points.index.tolist() == [0, 1, 2, 3]
    assert points.color.tolist() == [
        "#aa0000",
        "#00aa00",
        "#00aa00",
        NO_COLOR,
    ]


def test_the_map_draws_an_individual_moved_to_a_set_without_a_row():
    # The table refuses such a move; the model does not.
    store = make_store()
    store.selection.assign(0, -1)
    points = GeoMap(datastore=store).points()
    assert points.color.tolist()[0] == NO_COLOR


def test_the_map_survives_removing_the_set_that_gave_the_colour():
    store = make_store()
    new = store.selection.add_sample_set("D")
    store.selection.assign(1, new)
    geomap = GeoMap(datastore=store)
    new_color = store.selection.sample_sets.color[new]
    assert geomap.points().color.tolist()[1] == new_color
    store.selection.remove_sample_set(new)
    assert geomap.points().color.tolist()[1] == "#00aa00"  # set 1 again


def test_map_uses_the_chosen_tiles(ds, geomap):
    geomap.tiles_selector = "WorldImagery"
    assert geomap.__panel__().tiles == tiles_options["WorldImagery"]


def test_a_map_without_a_highlight_is_not_linked(geomap):
    assert geomap.__panel__().highlighted == []


def test_the_map_follows_the_highlight_and_sets_it(ds):
    highlight = Highlight()
    geomap = GeoMap(datastore=ds, highlight=highlight)
    widget = geomap.__panel__()
    first, second = widget.data.index[:2]
    highlight.set([second])
    assert widget.highlighted == [second]
    widget.highlighted = [first, second]
    assert highlight.individuals == sorted([first, second])


def test_a_rebuilt_map_keeps_the_highlight_and_replaces_the_old_link(ds):
    highlight = Highlight()
    geomap = GeoMap(datastore=ds, highlight=highlight)
    old = geomap.__panel__()
    highlight.set([int(old.data.index[0])])
    geomap.tiles_selector = "WorldImagery"
    new = geomap.__panel__()
    assert new is not old
    assert new.highlighted == highlight.individuals
    highlight.set([int(old.data.index[1])])
    assert new.highlighted == highlight.individuals
    assert old.highlighted != highlight.individuals  # no longer linked
