"""Tests for the map plot, which need no datastore."""

import numpy as np
import pandas as pd
import pytest

from tseda.compute import lonlat_to_mercator
from tseda.plots import MapPlot
from tseda.plots.map import TILES
from tseda.widgets import SampleMap


@pytest.fixture
def locations():
    return pd.DataFrame(
        {
            "longitude": [10.0, 11.0, None],
            "latitude": [50.0, 51.0, None],
            "color": ["#aa0000", "#00aa00", "#0000aa"],
        },
        index=[7, 8, 9],
    )


@pytest.fixture
def details():
    return pd.DataFrame({"name": ["a", "b", "c"]}, index=[7, 8, 9])


@pytest.fixture
def plot(locations, details):
    return MapPlot(locations=locations, details=details)


def drawn_keys(plot):
    """Return the keys of the points in the figure, which has the tiles too."""
    figure = plot.view.figure()
    return figure.renderers[-1].data_source.data["key"]


def count_redraws(plot):
    redraws = []
    original = plot._redraw
    plot._redraw = lambda: redraws.append(1) or original()
    return redraws


def test_the_plot_draws_the_points_in_a_sample_map(plot, locations):
    assert isinstance(plot.view, SampleMap)
    assert plot.view.data.index.tolist() == locations.index.tolist()
    assert plot.view.tiles == TILES["WorldPhysical"]
    assert plot.__panel__() is plot.view.__panel__()


def test_the_points_are_the_projected_locations(plot, locations):
    points = plot.points()
    x, y = lonlat_to_mercator(locations.longitude, locations.latitude)
    np.testing.assert_allclose(points.x, x)
    np.testing.assert_allclose(points.y, y)
    assert points.index.tolist() == [7, 8, 9]


def test_the_colours_are_passed_on_when_given(plot, locations):
    assert plot.points().color.tolist() == locations.color.tolist()
    plain = MapPlot(locations=locations.drop(columns="color"))
    assert "color" not in plain.points().columns


def test_a_point_without_a_location_is_kept_but_not_drawn(plot):
    assert plot.points().loc[9, ["x", "y"]].isna().all()
    assert drawn_keys(plot) == ["7", "8"]


def test_nothing_but_the_tiles_is_drawn_without_locations():
    plot = MapPlot()
    assert plot.points().empty
    # Only the tiles: the one renderer is the tile layer.
    assert len(plot.view.figure().renderers) == 1


def test_locations_need_longitude_and_latitude():
    plot = MapPlot()
    with pytest.raises(ValueError, match="longitude and latitude"):
        plot.locations = pd.DataFrame({"lon": [1.0], "lat": [2.0]})


def test_details_must_have_the_index_of_the_locations(plot):
    with pytest.raises(ValueError, match="same index"):
        plot.details = pd.DataFrame({"name": ["a"]}, index=[7])


def test_hover_details_are_shown(plot):
    hover = [
        tool
        for tool in plot.view.figure().tools
        if type(tool).__name__ == "HoverTool"
    ]
    assert ("name", "@d0") in hover[0].tooltips


def test_new_locations_redraw(plot, locations):
    plot.param.update(
        locations=locations.iloc[:2], details=plot.details.iloc[:2]
    )
    assert plot.view.data.index.tolist() == [7, 8]


def test_the_chosen_tiles_are_used(plot):
    plot.tiles = "WorldImagery"
    assert plot.view.tiles == TILES["WorldImagery"]


def test_the_tiles_are_offered_by_name(plot):
    assert plot.param.tiles.objects == list(TILES)


def test_the_controls_show_the_tiles(plot):
    assert plot.controls.parameters == ["tiles"]


@pytest.mark.parametrize("name", ["locations", "details", "tiles"])
def test_each_option_alone_redraws_once(plot, locations, details, name):
    redraws = count_redraws(plot)
    values = {
        "locations": locations.assign(color="#000000"),
        "details": details.assign(name="z"),
        "tiles": "WorldGrayCanvas",
    }
    setattr(plot, name, values[name])
    assert len(redraws) == 1


def test_a_batched_update_redraws_once(plot, locations, details):
    redraws = count_redraws(plot)
    plot.param.update(
        locations=locations.assign(color="#000000"),
        details=details.assign(name="z"),
        tiles="WorldGrayCanvas",
    )
    assert len(redraws) == 1


def test_highlighting_in_code_selects_the_points(plot):
    plot.highlighted = [8]
    assert plot.view.highlighted == [8]
    source = plot.view._source
    assert source.selected.indices == [1]


def test_brushing_the_map_sets_the_highlight(plot):
    plot.view.highlighted = [7, 8]
    assert plot.highlighted == [7, 8]


def test_the_highlight_set_at_construction_is_drawn(locations):
    plot = MapPlot(locations=locations, highlighted=[8])
    assert plot.view.highlighted == [8]
    assert plot.view._source.selected.indices == [1]


def test_a_highlighted_point_without_a_location_is_kept(plot):
    plot.highlighted = [9]
    assert plot.highlighted == [9]
    assert plot.view._source.selected.indices == []


def test_the_highlight_survives_a_redraw(plot):
    plot.highlighted = [8]
    plot.tiles = "WorldImagery"
    assert plot.highlighted == [8]
    assert plot.view._source.selected.indices == [1]
