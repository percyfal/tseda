"""Tests for the coalescence page."""

import os

import holoviews as hv
import panel as pn
import pytest
from bokeh.models import ColorBar

from tseda import app, datastore, model, vpages
from tseda.plots import (
    CoalescenceRatePlot,
    EdgePlot,
    WindowedCoalescencePlot,
)
from tseda.plots._coalescence import UNCALIBRATED_TEXT
from tseda.vpages.coalescence import (
    CoalescencePage,
    CoalescenceRates,
    Edges,
    WindowedCoalescence,
)

DATA = os.path.join(os.path.dirname(__file__), "data")


@pytest.fixture
def cds():
    """Return a `DataStore` of a tree sequence dated in generations."""
    tsm = model.TSModel(os.path.join(DATA, "test.trees.tsdate.tseda"))
    individuals_table, sample_sets_table = datastore.make_tables(tsm)
    return datastore.DataStore(
        tsm=tsm,
        individuals_table=individuals_table,
        sample_sets_table=sample_sets_table,
    )


SAMPLE_SET_VIEWS = [CoalescenceRates, WindowedCoalescence]


def first_set(ds):
    return next(iter(ds.selection.sample_sets_of()))


def count_builds(page):
    builds = []
    original = page.plot._build
    page.plot._build = lambda: builds.append(1) or original()
    return builds


def message_of(layout):
    """Return the text of the Markdown messages in a layout."""
    return [pane.object for pane in layout.select(pn.pane.Markdown)]


def test_the_page_is_registered():
    assert vpages.PAGES_MAP["coalescence"] is CoalescencePage
    assert vpages.PAGES_BY_TITLE["Coalescence"] is CoalescencePage


def test_the_app_builds_the_page(cds):
    component = app.DataStoreApp(datastore=cds, title="TSEda")
    page = component.pages["Coalescence"]
    assert isinstance(page, CoalescencePage)
    assert isinstance(page.__panel__(), pn.Column)
    assert isinstance(page.sidebar(), pn.Column)


def test_the_views_make_their_plots(cds):
    page = CoalescencePage(datastore=cds)
    assert isinstance(page.rates.plot, CoalescenceRatePlot)
    assert isinstance(page.windowed.plot, WindowedCoalescencePlot)
    assert isinstance(page.edges.plot, EdgePlot)
    for plot in (page.rates.plot, page.windowed.plot, page.edges.plot):
        assert plot.ts is cds.tsm.ts


@pytest.mark.parametrize("view_class", SAMPLE_SET_VIEWS)
def test_the_selection_reaches_the_plot(cds, view_class):
    view = view_class(datastore=cds)
    assert view.__panel__()[0] is view.plot.__panel__()
    selection = cds.selection
    sample_sets = selection.sample_sets_of()
    assert view.plot.sample_sets == sample_sets
    assert view.plot.names == selection.names_of(sample_sets)


def test_the_colours_reach_the_rate_plot(cds):
    view = CoalescenceRates(datastore=cds)
    view.__panel__()
    selection = cds.selection
    sample_sets = selection.sample_sets_of()
    assert view.plot.colors == selection.colors_of(sample_sets)


@pytest.mark.parametrize("view_class", SAMPLE_SET_VIEWS)
def test_sets_without_nodes_are_dropped(cds, monkeypatch, view_class):
    sample_sets = {**cds.selection.sample_sets_of(), 99: []}
    monkeypatch.setattr(
        cds.selection, "sample_sets_of", lambda *a, **k: sample_sets
    )
    view = view_class(datastore=cds)
    view.__panel__()
    assert 99 not in view.plot.sample_sets
    assert len(view.plot.sample_sets) == len(sample_sets) - 1


@pytest.mark.parametrize("view_class", SAMPLE_SET_VIEWS)
def test_the_views_warn_if_no_set_is_selected(cds, view_class):
    cds.selection.choose_sets([])
    view = view_class(datastore=cds)
    assert view.__panel__()[0] is view.sample_select_warning


def test_the_edge_plot_needs_no_selection(cds):
    cds.selection.choose_sets([])
    view = Edges(datastore=cds)
    assert view.__panel__() is view.plot.__panel__()
    assert view.plot.segments is not None or view.plot.heatmap is not None


def test_the_alert_belongs_to_the_view(cds):
    first = CoalescenceRates(datastore=cds)
    second = CoalescenceRates(datastore=cds)
    assert first.sample_select_warning is not second.sample_select_warning


def test_uncalibrated_times_give_the_message_of_the_plots(ds):
    for view_class in SAMPLE_SET_VIEWS:
        view = view_class(datastore=ds)
        layout = view.__panel__()
        assert UNCALIBRATED_TEXT in message_of(layout)
    edges = Edges(datastore=ds)
    edges.__panel__()
    assert edges.plot.segments is not None or edges.plot.heatmap is not None


def test_the_rate_plot_draws_curves_for_calibrated_times(cds):
    view = CoalescenceRates(datastore=cds)
    view.__panel__()
    assert view.plot.curves is not None


def test_the_windowed_plot_draws_for_calibrated_times(cds):
    view = WindowedCoalescence(datastore=cds)
    view.__panel__()
    assert view.plot.heatmap is not None


def show_in_browser(view):
    """Render a view as a browser that shows it does."""
    layout = view.__panel__()
    layout.get_root()
    return layout


@pytest.mark.parametrize("view_class", SAMPLE_SET_VIEWS)
def test_a_shown_view_follows_a_new_name(cds, view_class):
    view = view_class(datastore=cds)
    show_in_browser(view)
    cds.selection.rename_sample_set(first_set(cds), "Renamed")
    assert "Renamed" in view.plot.names.values()


def test_a_shown_view_follows_a_new_colour(cds):
    view = CoalescenceRates(datastore=cds)
    show_in_browser(view)
    first = first_set(cds)
    name = cds.selection.names()[first]
    cds.selection.recolor_sample_set(first, "#123456")
    assert view.plot.colors[name] == "#123456"


def test_a_new_colour_does_not_draw_the_rate_plot_again(cds):
    view = CoalescenceRates(datastore=cds)
    show_in_browser(view)
    builds = count_builds(view)
    cds.selection.recolor_sample_set(first_set(cds), "#123456")
    assert builds == []


@pytest.mark.parametrize("view_class", SAMPLE_SET_VIEWS)
def test_a_view_that_is_not_shown_waits(cds, view_class):
    view = view_class(datastore=cds)
    view.__panel__()
    builds = count_builds(view)
    first = first_set(cds)
    cds.selection.rename_sample_set(first, "Renamed")
    assert builds == []
    view.__panel__()  # shown now
    assert builds == [1]
    assert view.plot.names[first] == "Renamed"


@pytest.mark.parametrize("view_class", SAMPLE_SET_VIEWS)
def test_a_hidden_view_is_left_alone(cds, view_class):
    view = view_class(datastore=cds)
    holder = pn.Column(view)
    holder.get_root()
    builds = count_builds(view)
    first = first_set(cds)
    cds.selection.rename_sample_set(first, "Renamed 1")
    assert builds == [1]
    holder[:] = [pn.pane.Markdown("another page")]
    cds.selection.rename_sample_set(first, "Renamed 2")
    assert builds == [1]
    view.__panel__()
    assert builds == [1, 1]
    assert view.plot.names[first] == "Renamed 2"


def find(widget_holder, name):
    """Return the widget called `name` in a layout."""
    return next(
        w for w in widget_holder.select(pn.widgets.Widget) if w.name == name
    )


def test_the_sidebar_has_a_card_for_each_plot(cds):
    page = CoalescencePage(datastore=cds)
    cards = [c for c in page.sidebar() if isinstance(c, pn.Card)]
    assert [c.title for c in cards] == [
        "Coalescence rate options",
        "Windowed coalescence options",
        "Edge plot options",
    ]


def test_the_controls_in_the_sidebar_drive_the_plots(cds):
    page = CoalescencePage(datastore=cds)
    page.rates.__panel__()
    page.windowed.__panel__()
    bins = find(page.rates.sidebar(), "Time bins")
    bins.value = 7
    assert page.rates.plot.num_bins == 7
    width = find(page.windowed.sidebar(), "Window size")
    width.value = 12345
    assert page.windowed.plot.window_size == 12345


def test_the_plots_along_the_genome_share_one_x_range(cds):
    page = CoalescencePage(datastore=cds)
    shared = page.windowed.plot.x_range
    assert shared is page.edges.plot.x_range
    assert (shared.start, shared.end) == (0, cds.tsm.ts.sequence_length)
    page.windowed.__panel__()
    page.edges.__panel__()
    heatmap = hv.render(page.windowed.plot.heatmap.heatmap())
    edges = hv.render(page.edges.plot.segments.segments())
    assert heatmap.x_range is shared
    assert edges.x_range is shared


def test_the_coalescence_rates_have_their_own_x_range(cds):
    page = CoalescencePage(datastore=cds)
    assert not hasattr(page.rates.plot, "x_range")


def test_the_plot_areas_of_the_heatmap_and_the_edges_line_up(cds):
    page = CoalescencePage(datastore=cds)
    page.windowed.__panel__()
    page.edges.__panel__()
    heatmap = hv.render(page.windowed.plot.heatmap.heatmap())
    edges = hv.render(page.edges.plot.segments.segments())
    assert heatmap.min_border_left == edges.min_border_left
    assert heatmap.min_border_right == edges.min_border_right
    # a colour bar at the side would take width from the plot area
    assert not any(isinstance(m, ColorBar) for m in heatmap.right)
    assert any(isinstance(m, ColorBar) for m in heatmap.above)


def test_the_plot_areas_line_up_when_the_edges_are_a_grid(cds):
    page = CoalescencePage(datastore=cds)
    page.edges.plot.max_edges = 1
    page.windowed.__panel__()
    page.edges.__panel__()
    heatmap = hv.render(page.windowed.plot.heatmap.heatmap())
    grid = hv.render(page.edges.plot.heatmap.heatmap())
    assert heatmap.min_border_left == grid.min_border_left
    assert heatmap.min_border_right == grid.min_border_right
    assert any(isinstance(m, ColorBar) for m in grid.above)


def test_the_plots_of_the_page_are_drawn_once_when_it_is_made(
    cds, monkeypatch
):
    builds = {}
    for kind in (CoalescenceRatePlot, WindowedCoalescencePlot, EdgePlot):
        original = kind._build

        def counting(self, original=original, name=kind.__name__):
            builds[name] = builds.get(name, 0) + 1
            return original(self)

        monkeypatch.setattr(kind, "_build", counting)
    CoalescencePage(datastore=cds)
    # An option set after the plot is made would draw it again.
    assert builds == {
        "CoalescenceRatePlot": 1,
        "WindowedCoalescencePlot": 1,
        "EdgePlot": 1,
    }
