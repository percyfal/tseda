"""Tests for the map page: how it feeds the map plot."""

import numpy as np
import pandas as pd
import pytest

from tseda import datastore
from tseda.compute import lonlat_to_mercator
from tseda.plots import MapPlot
from tseda.selection import NO_COLOR, Highlight
from tseda.vpages.map import GeoMap


@pytest.fixture
def geomap(ds):
    return GeoMap(datastore=ds)


def test_map_draws_the_selected_individuals_by_id(ds, geomap):
    inds = ds.selection.individuals
    plot = geomap.__panel__()
    assert isinstance(plot, MapPlot)
    assert plot is geomap.plot
    assert plot.view.data.index.tolist() == inds.index[inds.selected].tolist()


def test_map_points_are_the_projected_locations(ds, geomap):
    inds = ds.selection.individuals
    points = geomap.__panel__().points()
    x, y = lonlat_to_mercator(
        inds.loc[points.index].longitude, inds.loc[points.index].latitude
    )
    np.testing.assert_allclose(points.x, x)
    np.testing.assert_allclose(points.y, y)


def test_map_colours_follow_the_sample_sets(ds, geomap):
    inds = ds.selection.individuals
    table = ds.selection.sample_sets
    points = geomap.locations()
    expected = table.color[inds.loc[points.index].sample_set_id].tolist()
    assert points.color.tolist() == expected


def test_unselected_individuals_are_not_on_the_map(ds, geomap):
    for individual in range(3):
        ds.selection.override(individual, False)
    assert not {0, 1, 2} & set(geomap.locations().index)


def test_map_details_are_aligned_with_the_points(ds, geomap):
    # Leave out the first individuals so that ids differ from positions.
    for individual in range(3):
        ds.selection.override(individual, False)
    points = geomap.locations()
    details = geomap.details(points)
    expected = ds.selection.individual_details().loc[points.index]
    pd.testing.assert_frame_equal(details, expected)
    # The sample set is shown by name, not by id.
    inds = ds.selection.individuals
    names = ds.selection.names_of(inds.sample_set_id.unique())
    expected_sets = inds.loc[points.index].sample_set_id.map(names)
    assert details["sample set"].tolist() == expected_sets.tolist()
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
    points = GeoMap(datastore=store).locations()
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
    points = GeoMap(datastore=store).locations()
    assert points.color.tolist()[0] == NO_COLOR


def test_the_map_survives_removing_the_set_that_gave_the_colour():
    store = make_store()
    new = store.selection.add_sample_set("D")
    store.selection.assign(1, new)
    geomap = GeoMap(datastore=store)
    new_color = store.selection.sample_sets.color[new]
    assert geomap.locations().color.tolist()[1] == new_color
    store.selection.remove_sample_set(new)
    assert geomap.locations().color.tolist()[1] == "#00aa00"  # set 1 again


def test_the_map_has_the_locations_colours_and_details_of_the_page(ds, geomap):
    plot = geomap.__panel__()
    locations = geomap.locations()
    pd.testing.assert_frame_equal(plot.locations, locations)
    pd.testing.assert_frame_equal(plot.details, geomap.details(locations))


def test_the_sidebar_has_the_tile_choice_of_the_plot(geomap):
    card = geomap.sidebar()
    assert card.title == "Map options"
    parameters = ["tiles", "zoom"]
    assert geomap.plot.controls.parameters == parameters
    assert any(
        getattr(item, "parameters", None) == parameters for item in card
    )


def test_two_pages_do_not_share_their_plot(ds):
    first, second = GeoMap(datastore=ds), GeoMap(datastore=ds)
    first.plot.tiles = "WorldImagery"
    assert second.plot.tiles == "WorldPhysical"


def test_a_map_without_a_highlight_is_not_linked(geomap):
    assert geomap.__panel__().highlighted == []


def test_the_map_follows_the_highlight_and_sets_it(ds):
    highlight = Highlight()
    geomap = GeoMap(datastore=ds, highlight=highlight)
    plot = geomap.__panel__()
    first, second = plot.view.data.index[:2]
    highlight.set([second])
    assert plot.highlighted == [second]
    plot.highlighted = [first, second]
    assert highlight.individuals == sorted([first, second])


def test_a_redrawn_map_keeps_the_highlight(ds):
    highlight = Highlight()
    geomap = GeoMap(datastore=ds, highlight=highlight)
    plot = geomap.__panel__()
    highlight.set([int(plot.view.data.index[0])])
    plot.tiles = "WorldImagery"
    assert geomap.__panel__() is plot
    assert plot.highlighted == highlight.individuals
    highlight.set([int(plot.view.data.index[1])])
    assert plot.highlighted == highlight.individuals


def test_map_details_name_an_individual_without_a_name(tsm):
    individuals_table, sample_sets_table = datastore.make_tables(tsm)
    first = individuals_table.table.index[0]
    individuals_table.table["name"] = individuals_table.table["name"].astype(
        object
    )
    individuals_table.table.loc[first, "name"] = None
    store = datastore.DataStore(
        tsm=tsm,
        individuals_table=individuals_table,
        sample_sets_table=sample_sets_table,
    )
    page = GeoMap(datastore=store)
    details = page.details(page.locations())
    assert details.loc[first, "name"] == f"individual {first}"
    assert not details.isna().any().any()
