"""Tests for the topologies page."""

import panel as pn
import pytest

from tseda import app, vpages
from tseda.plots import TopologyWeightsPlot
from tseda.plots.topologies import NO_PLOT_TEXT, WRONG_NUMBER_TEXT
from tseda.vpages.topologies import TopologiesPage, TopologyWeights
from tseda.widgets import StackedArea


@pytest.fixture
def tds(ds):
    """Return a `DataStore` with four sample sets selected."""
    choose(ds, 4)
    return ds


def choose(ds, count):
    """Select the first `count` sample sets."""
    ds.selection.choose_sets(list(ds.selection.names())[:count])


def count_builds(view):
    builds = []
    original = view.plot._build
    view.plot._build = lambda: builds.append(1) or original()
    return builds


def texts_of(layout):
    return [pane.object for pane in layout.select(pn.pane.Markdown)]


def show_in_browser(view):
    """Render a view as a browser that shows it does."""
    layout = view.__panel__()
    layout.get_root()
    return layout


def find(holder, name):
    """Return the widget called `name` in a layout."""
    return next(w for w in holder.select(pn.widgets.Widget) if w.name == name)


def test_the_page_is_registered():
    assert vpages.PAGES_MAP["topologies"] is TopologiesPage
    assert vpages.PAGES_BY_TITLE["Topologies"] is TopologiesPage
    keys = [page.key for page in vpages.PAGES]
    assert keys.index("topologies") == keys.index("coalescence") + 1


def test_the_app_builds_the_page(tds):
    component = app.DataStoreApp(datastore=tds, title="TSEda")
    page = component.pages["Topologies"]
    assert isinstance(page, TopologiesPage)
    assert isinstance(page.__panel__(), pn.Column)
    assert isinstance(page.sidebar(), pn.Column)


def test_the_view_makes_the_plot_of_the_tree_sequence(tds):
    view = TopologyWeights(datastore=tds)
    assert isinstance(view.plot, TopologyWeightsPlot)
    assert view.plot.ts is tds.tsm.ts


def test_the_selection_reaches_the_plot(tds):
    view = TopologyWeights(datastore=tds)
    assert view.__panel__() is view.plot.__panel__()
    selection = tds.selection
    sample_sets = selection.sample_sets_of()
    assert len(sample_sets) == 4
    assert view.plot.sample_sets == sample_sets
    assert view.plot.names == selection.names_of(sample_sets)


def test_four_sets_draw_the_areas(tds):
    view = TopologyWeights(datastore=tds)
    view.__panel__()
    assert isinstance(view.plot.areas, StackedArea)
    assert len(view.plot.areas.data) == 40


@pytest.mark.parametrize(
    ("count", "text"),
    [(0, NO_PLOT_TEXT), (3, WRONG_NUMBER_TEXT), (6, WRONG_NUMBER_TEXT)],
)
def test_another_number_of_sets_shows_the_message_of_the_plot(ds, count, text):
    choose(ds, count)
    view = TopologyWeights(datastore=ds)
    layout = view.__panel__()
    assert layout is view.plot.__panel__()
    assert view.plot.areas is None
    assert texts_of(layout) == [text]


def test_sets_without_nodes_are_dropped(tds, monkeypatch):
    sample_sets = {**tds.selection.sample_sets_of(), 99: []}
    monkeypatch.setattr(
        tds.selection, "sample_sets_of", lambda *a, **k: sample_sets
    )
    view = TopologyWeights(datastore=tds)
    view.__panel__()
    assert 99 not in view.plot.sample_sets
    assert view.plot.areas is not None


def test_the_plot_works_on_uncalibrated_times(tds):
    assert tds.tsm.ts.time_units != "generations"
    view = TopologyWeights(datastore=tds)
    view.__panel__()
    assert view.plot.areas is not None


def test_a_shown_view_follows_a_new_name(tds):
    view = TopologyWeights(datastore=tds)
    show_in_browser(view)
    first = next(iter(tds.selection.sample_sets_of()))
    tds.selection.rename_sample_set(first, "Renamed")
    assert "Renamed" in view.plot.names.values()
    assert any("Renamed" in str(c) for c in view.plot.areas.data.columns)


def test_a_new_colour_does_not_draw_the_plot_again(tds):
    view = TopologyWeights(datastore=tds)
    show_in_browser(view)
    builds = count_builds(view)
    first = next(iter(tds.selection.sample_sets_of()))
    tds.selection.recolor_sample_set(first, "#123456")
    assert builds == []


def test_the_message_gives_way_to_the_plot_when_sets_are_selected(ds):
    choose(ds, 3)
    view = TopologyWeights(datastore=ds)
    show_in_browser(view)
    assert view.plot.areas is None
    choose(ds, 4)
    assert view.plot.areas is not None
    choose(ds, 6)
    assert view.plot.areas is None


def test_a_view_that_is_not_shown_waits(tds):
    view = TopologyWeights(datastore=tds)
    view.__panel__()
    builds = count_builds(view)
    first = next(iter(tds.selection.sample_sets_of()))
    tds.selection.rename_sample_set(first, "Renamed")
    assert builds == []
    view.__panel__()  # shown now
    assert builds == [1]
    assert view.plot.names[first] == "Renamed"


def test_a_hidden_view_is_left_alone(tds):
    view = TopologyWeights(datastore=tds)
    holder = pn.Column(view)
    holder.get_root()
    builds = count_builds(view)
    first = next(iter(tds.selection.sample_sets_of()))
    tds.selection.rename_sample_set(first, "Renamed 1")
    assert builds == [1]
    holder[:] = [pn.pane.Markdown("another page")]
    tds.selection.rename_sample_set(first, "Renamed 2")
    assert builds == [1]
    view.__panel__()
    assert builds == [1, 1]
    assert view.plot.names[first] == "Renamed 2"


def test_the_sidebar_has_a_card_with_the_controls_of_the_plot(tds):
    page = TopologiesPage(datastore=tds)
    cards = [c for c in page.sidebar() if isinstance(c, pn.Card)]
    assert [c.title for c in cards] == ["Topology weights options"]


def test_the_controls_in_the_sidebar_drive_the_plot(tds):
    page = TopologiesPage(datastore=tds)
    page.weights.__panel__()
    width = find(page.weights.sidebar(), "Window size")
    width.value = 12345
    assert page.weights.plot.window_size == 12345
    trees = find(page.weights.sidebar(), "Trees per window")
    trees.value = 3
    assert page.weights.plot.trees_per_window == 3


def test_the_sidebar_cites_the_paper(tds):
    page = TopologiesPage(datastore=tds)
    markdown = " ".join(texts_of(page.sidebar()))
    assert "10.1534/genetics.116.194720" in markdown


def test_the_plot_is_drawn_once_when_the_page_is_made(tds, monkeypatch):
    builds = []
    original = TopologyWeightsPlot._build

    def counting(self):
        builds.append(1)
        return original(self)

    monkeypatch.setattr(TopologyWeightsPlot, "_build", counting)
    TopologiesPage(datastore=tds)
    assert builds == [1]
