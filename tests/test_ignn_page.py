"""Tests for the iGNN page."""

import json

import numpy as np
import panel as pn

from tseda.compute import gnn_haplotypes, windows_from_size
from tseda.selection import NO_COLOR, Highlight
from tseda.vpages.ignn import (
    GNNHaplotype,
    IGNNPage,
    VBar,
    populated_sample_sets,
)
from tseda.widgets import StackedBar


def populated(ds, count):
    sample_sets = ds.selection.sample_sets_of()
    return {key: sample_sets[key] for key in list(sample_sets)[:count]}


def use_sample_sets(ds, monkeypatch, sample_sets):
    monkeypatch.setattr(
        ds.selection, "sample_sets_of", lambda *a, **k: sample_sets
    )


def test_vbar_page_draws_a_bar_per_sample_grouped_by_set_name(ds, monkeypatch):
    sample_sets = populated(ds, 2)
    use_sample_sets(ds, monkeypatch, sample_sets)
    widget = VBar(datastore=ds).__panel__()
    assert isinstance(widget, StackedBar)
    names = ds.selection.names()
    expected = [
        (names[key], node)
        for key, nodes in sample_sets.items()
        for node in nodes
    ]
    assert widget.data.index.tolist() == expected
    assert widget.data.columns.tolist() == [names[key] for key in sample_sets]
    assert widget.details.index.equals(widget.data.index)
    assert list(widget.details.columns) == ["individual", "name"]


def test_vbar_page_hover_details_belong_to_the_sample(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    ts = ds.tsm.ts
    details = VBar(datastore=ds).__panel__().details
    for node in (3, 6):
        individual = ts.node(node).individual
        # Nodes and individuals are numbered differently (two nodes each).
        assert node != individual
        expected = json.loads(ts.individual(individual).metadata)["SM"]
        row = details.xs(node, level="sample").iloc[0]
        assert row["individual"] == individual
        assert row["name"] == expected


def test_vbar_page_colours_follow_the_sample_set_names(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    widget = VBar(datastore=ds).__panel__()
    by_name = ds.selection.color_by_name()
    for column in widget.data.columns:
        assert widget.colors[column] == by_name[column]


def test_vbar_page_drops_sample_sets_without_nodes(ds, monkeypatch):
    sample_sets = {**populated(ds, 2), 99: []}
    use_sample_sets(ds, monkeypatch, sample_sets)
    widget = VBar(datastore=ds).__panel__()
    names = ds.selection.names()
    expected = [names[key] for key in populated(ds, 2)]
    assert widget.data.columns.tolist() == expected


def test_vbar_page_sorts_by_the_chosen_sample_set(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    page = VBar(datastore=ds)
    name = next(iter(ds.selection.names().values()))
    page.sorting = name
    page.sort_order = "Descending"
    widget = page.__panel__()
    assert widget.sort_by == name
    assert widget.sort_order == "Descending"


def test_vbar_page_warns_if_no_sample_set_has_nodes(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, {99: []})
    assert isinstance(VBar(datastore=ds).__panel__(), pn.pane.Alert)


def test_vbar_page_sort_options_are_the_plotted_sample_sets(ds, monkeypatch):
    # An unselected set, or one without nodes, cannot be a sort column.
    sample_sets = {**populated(ds, 1), 99: []}
    use_sample_sets(ds, monkeypatch, sample_sets)
    page = VBar(datastore=ds)
    plotted = [ds.selection.names()[key] for key in populated(ds, 1)]
    page.__panel__()
    assert page.param.sorting.objects == ["", *plotted]


def test_vbar_page_clears_a_sort_choice_that_is_no_longer_plotted(
    ds, monkeypatch
):
    names = ds.selection.names()
    first, second = list(populated(ds, 2))
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    page = VBar(datastore=ds)
    page.sorting = names[second]
    assert page.__panel__().sort_by == names[second]
    use_sample_sets(ds, monkeypatch, {first: populated(ds, 2)[first]})
    widget = page.__panel__()
    assert page.sorting is None
    assert widget.sort_by is None
    assert widget.data.columns.tolist() == [names[first]]


def test_vbar_page_sort_direction_is_disabled_without_a_sort_column(
    ds, monkeypatch
):
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    page = VBar(datastore=ds)
    select = page.sidebar()[1]
    assert select.disabled
    page.sorting = next(iter(ds.selection.names().values()))
    assert not select.disabled


def haplotype_widgets(ds, page):
    nodes = ds.selection.individuals["nodes"][page.individual_id]
    return page.plots(nodes, populated_sample_sets(ds))


def test_haplotype_page_draws_an_area_plot_per_node(ds):
    page = GNNHaplotype(datastore=ds, individual_id=0, window_size=50000)
    nodes = ds.selection.individuals["nodes"][0]
    widgets = haplotype_widgets(ds, page)
    assert len(widgets) == len(nodes)
    ts = ds.tsm.ts
    windows = windows_from_size(ts, 50000)
    names = ds.selection.names()
    sample_sets = populated_sample_sets(ds)
    for node, widget in zip(nodes, widgets, strict=True):
        expected = gnn_haplotypes(ts, [node], sample_sets, windows)
        assert widget.data.index.tolist() == [
            (start, end) for _, start, end in expected.index
        ]
        assert widget.data.columns.tolist() == [names[k] for k in sample_sets]
        np.testing.assert_allclose(
            widget.data.to_numpy(), expected.to_numpy(), equal_nan=True
        )


def test_haplotype_page_plots_differ_between_haplotypes(ds):
    page = GNNHaplotype(datastore=ds, individual_id=0, window_size=50000)
    first, second = haplotype_widgets(ds, page)[:2]
    assert not np.array_equal(
        first.data.to_numpy(), second.data.to_numpy(), equal_nan=True
    )


def test_haplotype_page_colours_follow_the_sample_set_names(ds):
    page = GNNHaplotype(datastore=ds, individual_id=0, window_size=50000)
    by_name = ds.selection.color_by_name()
    for widget in haplotype_widgets(ds, page):
        for column in widget.data.columns:
            assert widget.colors[column] == by_name[column]


def test_haplotype_page_headings_name_the_nodes(ds):
    page = GNNHaplotype(datastore=ds, individual_id=0, window_size=50000)
    nodes = ds.selection.individuals["nodes"][0]
    headings = [
        w.object for w in page.__panel__() if type(w) is pn.pane.Markdown
    ]
    assert headings == [
        f"### Haplotype {i} (sample id {node})" for i, node in enumerate(nodes)
    ]


def test_haplotype_page_shows_one_plot_pane_per_node(ds):
    page = GNNHaplotype(datastore=ds, individual_id=0, window_size=50000)
    nodes = ds.selection.individuals["nodes"][0]
    panes = [w for w in page.__panel__() if isinstance(w, pn.pane.Bokeh)]
    assert len(panes) == len(nodes)
    # Each pane shows the data of its own node (not one plot twice).
    data = page.gnn(nodes, populated_sample_sets(ds))
    for pane, node in zip(panes, nodes, strict=True):
        shown = pane.object.renderers[0].data_source.data
        expected = data.xs(node, level="node")
        for position, name in enumerate(expected.columns):
            np.testing.assert_allclose(
                shown[f"s{position}"],
                np.repeat(expected[name].to_numpy(), 2),  # drawn as steps
            )
    first, second = (p.object.renderers[0].data_source.data for p in panes[:2])
    assert not np.allclose(first["s0"], second["s0"])


def test_haplotype_page_warns_if_no_sample_set_has_nodes(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, {99: []})
    page = GNNHaplotype(datastore=ds, individual_id=0)
    column = page.__panel__()
    assert not any(isinstance(w, pn.pane.Bokeh) for w in column)
    assert page.warning_pane.visible


def test_haplotype_page_asks_for_an_individual_id(ds):
    column = GNNHaplotype(datastore=ds).__panel__()
    assert not any(isinstance(w, pn.pane.Bokeh) for w in column)


def linked_page(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    page = IGNNPage(datastore=ds)
    return page, page.geomap.__panel__(), page.vbar.__panel__()


def test_the_page_links_the_map_and_the_bars_by_individual(ds, monkeypatch):
    page, geomap, bars = linked_page(ds, monkeypatch)
    individual = int(geomap.data.index[0])
    nodes = list(ds.tsm.ts.individual(individual).nodes)
    geomap.highlighted = [individual]
    assert sorted(bars.highlighted) == sorted(nodes)
    assert page.highlight.individuals == [individual]


def test_brushing_one_node_highlights_its_individual_on_the_map(
    ds, monkeypatch
):
    _page, geomap, bars = linked_page(ds, monkeypatch)
    individual = int(geomap.data.index[0])
    node = ds.tsm.ts.individual(individual).nodes[0]
    bars.highlighted = [int(node)]
    assert geomap.highlighted == [individual]
    assert sorted(bars.highlighted) == sorted(
        ds.tsm.ts.individual(individual).nodes
    )


def test_a_rebuilt_bar_plot_keeps_the_highlight(ds, monkeypatch):
    page, geomap, old = linked_page(ds, monkeypatch)
    individual = int(geomap.data.index[0])
    geomap.highlighted = [individual]
    page.vbar.sorting = next(iter(ds.selection.names().values()))
    new = page.vbar.__panel__()
    assert new is not old
    assert new.highlighted == page.highlight.nodes()
    geomap.highlighted = []
    assert new.highlighted == []
    assert old.highlighted != []  # the old plot is no longer linked


def test_the_page_uses_the_highlight_it_is_given(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    highlight = Highlight()
    page = IGNNPage(datastore=ds, highlight=highlight)
    assert page.highlight is highlight
    assert page.geomap.highlight is highlight
    assert page.vbar.highlight is highlight


def test_the_page_makes_its_own_highlight_when_it_is_given_none(ds):
    page = IGNNPage(datastore=ds)
    assert isinstance(page.highlight, Highlight)
    nodes = page.highlight.individual_nodes
    for individual in (0, 5):
        assert nodes[individual] == list(
            ds.tsm.ts.individual(individual).nodes
        )


def test_the_page_does_not_read_the_legacy_tables(no_legacy_tables):
    ds = no_legacy_tables
    names = set(ds.selection.names().values())
    widget = VBar(datastore=ds).__panel__()
    assert isinstance(widget, StackedBar)
    assert set(widget.data.columns) <= names
    haplotypes = GNNHaplotype(datastore=ds, individual_id=0, window_size=50000)
    assert any(isinstance(w, pn.pane.Bokeh) for w in haplotypes.__panel__())
    page = IGNNPage(datastore=ds)
    assert page.highlight.param.values()["individual_nodes"]
    page.__panel__()


def test_a_set_without_a_row_is_labelled_and_grey(ds_unnamed):
    ds = ds_unnamed
    widget = VBar(datastore=ds).__panel__()
    assert "Set -1" in widget.data.columns
    assert "Set -1" in widget.data.index.get_level_values("sample set")
    assert widget.param.values()["colors"]["Set -1"] == NO_COLOR
    page = GNNHaplotype(datastore=ds, individual_id=0, window_size=50000)
    sample_sets = populated_sample_sets(ds)
    assert "Set -1" in page.gnn(
        ds.selection.individuals["nodes"][0], sample_sets
    )
    plots = page.plots(ds.selection.individuals["nodes"][0], sample_sets)
    assert plots[0].param.values()["colors"]["Set -1"] == NO_COLOR


def test_a_rename_is_shown_when_the_page_is_shown_again(ds):
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.rename_sample_set(first, "Renamed")
    widget = VBar(datastore=ds).__panel__()
    assert "Renamed" in widget.data.columns
    assert "Renamed" in widget.colors


def test_the_bar_plot_is_unlinked_when_the_warning_replaces_it(
    ds, monkeypatch
):
    page, geomap, bars = linked_page(ds, monkeypatch)
    use_sample_sets(ds, monkeypatch, {})
    assert page.vbar.__panel__() is page.vbar.warning_pane
    individual = int(geomap.data.index[0])
    geomap.highlighted = [individual]
    assert bars.highlighted == []  # the old plot no longer follows
    # A linked plot would clear the model. Both assignments change the
    # value: setting the value it already has notifies nobody.
    bars.highlighted = [int(ds.tsm.ts.individual(individual).nodes[0])]
    bars.highlighted = []
    assert page.highlight.individuals == [individual]


def test_haplotype_plots_share_their_x_axis_by_default(ds):
    page = GNNHaplotype(datastore=ds, individual_id=0, window_size=50000)
    first, second = haplotype_widgets(ds, page)[:2]
    assert page.link_x_axes
    assert first.x_range is not None
    assert first.x_range is second.x_range
    assert first.figure().x_range is second.figure().x_range


def test_haplotype_plots_keep_their_own_x_axes_when_not_linked(ds):
    page = GNNHaplotype(
        datastore=ds, individual_id=0, window_size=50000, link_x_axes=False
    )
    first, second = haplotype_widgets(ds, page)[:2]
    assert first.x_range is None
    assert first.figure().x_range is not second.figure().x_range


def test_the_link_is_made_again_when_the_plots_are_redrawn(ds):
    page = GNNHaplotype(datastore=ds, individual_id=0, window_size=50000)
    before = {
        w.object.x_range for w in page.__panel__() if type(w) is pn.pane.Bokeh
    }
    page.window_size = 100000
    after = {
        w.object.x_range for w in page.__panel__() if type(w) is pn.pane.Bokeh
    }
    assert len(before) == len(after) == 1
    assert before != after  # a new individual or window size starts unzoomed


def test_the_option_is_in_the_sidebar(ds):
    page = GNNHaplotype(datastore=ds)
    labels = [getattr(w, "name", None) for w in page.sidebar()]
    assert "Link x-axes" in labels
