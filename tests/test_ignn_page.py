"""Tests for the iGNN page."""

import json

import numpy as np
import panel as pn
import pytest

from tseda import datastore
from tseda.compute import gnn_haplotypes, windows_from_size
from tseda.plots.gnn import BAR_TEXT
from tseda.selection import NO_COLOR, Highlight, individual_nodes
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


def test_vbar_page_gives_the_selection_to_the_plot(ds, monkeypatch):
    sample_sets = populated(ds, 2)
    use_sample_sets(ds, monkeypatch, sample_sets)
    page = VBar(datastore=ds)
    layout = page.__panel__()
    assert layout[0] is page.plot.__panel__()
    names = ds.selection.names()
    colors = ds.selection.color_by_name()
    widget = page.plot.bars
    assert isinstance(widget, StackedBar)
    expected = [
        (names[key], node)
        for key, nodes in sample_sets.items()
        for node in nodes
    ]
    assert widget.data.index.tolist() == expected
    assert widget.data.columns.tolist() == [names[key] for key in sample_sets]
    for column in widget.data.columns:
        assert widget.colors[column] == colors[column]


def test_vbar_page_hover_details_belong_to_the_sample(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    ts = ds.tsm.ts
    page = VBar(datastore=ds)
    page.__panel__()
    details = page.plot.bars.details
    for node in (3, 6):
        individual = ts.node(node).individual
        # Nodes and individuals are numbered differently (two nodes each).
        assert node != individual
        expected = json.loads(ts.individual(individual).metadata)["SM"]
        row = details.xs(node, level="sample").iloc[0]
        assert row["individual"] == individual
        assert row["name"] == expected


def test_vbar_page_drops_sample_sets_without_nodes(ds, monkeypatch):
    sample_sets = {**populated(ds, 2), 99: []}
    use_sample_sets(ds, monkeypatch, sample_sets)
    page = VBar(datastore=ds)
    page.__panel__()
    names = ds.selection.names()
    expected = [names[key] for key in populated(ds, 2)]
    assert page.plot.bars.data.columns.tolist() == expected
    assert page.plot.param.sorting.objects == ["", *expected]


def test_vbar_page_warns_if_no_sample_set_has_nodes(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, {99: []})
    page = VBar(datastore=ds)
    assert page.__panel__()[0] is page.warning_pane
    assert page.plot.bars is None


def test_vbar_page_follows_a_changed_selection(ds, monkeypatch):
    names = ds.selection.names()
    first, second = list(populated(ds, 2))
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    page = VBar(datastore=ds)
    page.__panel__()
    page.plot.sorting = names[second]
    assert page.plot.bars.sort_by == names[second]
    use_sample_sets(ds, monkeypatch, {first: populated(ds, 2)[first]})
    page.__panel__()
    assert page.plot.sorting is None
    assert page.plot.bars.data.columns.tolist() == [names[first]]


def test_vbar_page_has_the_options_of_the_plot_in_the_sidebar(ds):
    page = VBar(datastore=ds)
    card = page.sidebar()
    assert len(card) == 1
    assert len(card[0]) == 2  # sort by, sort order


def haplotype_areas(ds, page):
    page.__panel__()
    return page.plot.areas


def test_haplotype_page_draws_an_area_plot_per_node(ds):
    page = GNNHaplotype(datastore=ds, individual_id=0)
    page.plot.window_size = 50000
    nodes = ds.selection.individuals["nodes"][0]
    areas = haplotype_areas(ds, page)
    assert len(areas) == len(nodes)
    ts = ds.tsm.ts
    windows = windows_from_size(ts, 50000)
    names = ds.selection.names()
    sample_sets = populated_sample_sets(ds)
    colors = ds.selection.color_by_name()
    for node, area in zip(nodes, areas, strict=True):
        expected = gnn_haplotypes(ts, [node], sample_sets, windows)
        assert area.data.index.tolist() == [
            (start, end) for _, start, end in expected.index
        ]
        assert area.data.columns.tolist() == [names[k] for k in sample_sets]
        np.testing.assert_allclose(
            area.data.to_numpy(), expected.to_numpy(), equal_nan=True
        )
        for column in area.data.columns:
            assert area.colors[column] == colors[column]


def test_haplotype_page_headings_name_the_nodes(ds):
    page = GNNHaplotype(datastore=ds, individual_id=0)
    nodes = ds.selection.individuals["nodes"][0]
    headings = [
        w.object
        for w in page.__panel__().objects[-1]
        if type(w) is pn.pane.Markdown
    ]
    assert headings == [
        f"### Haplotype {i} (sample id {node})" for i, node in enumerate(nodes)
    ]


def test_haplotype_page_shows_the_plot_of_its_own_individual(ds):
    page = GNNHaplotype(datastore=ds, individual_id=0)
    column = page.__panel__()
    assert page.plot.__panel__() in column.objects
    first = [a.data.to_numpy() for a in page.plot.areas]
    page.individual_id = 1
    column = page.__panel__()
    assert page.plot.__panel__() in column.objects
    second = [a.data.to_numpy() for a in page.plot.areas]
    nodes = ds.selection.individuals["nodes"][1]
    assert page.plot.nodes == [int(node) for node in nodes]
    assert not np.array_equal(first[0], second[0], equal_nan=True)


def test_haplotype_page_warns_if_no_sample_set_has_nodes(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, {99: []})
    page = GNNHaplotype(datastore=ds, individual_id=0)
    column = page.__panel__()
    assert page.plot.__panel__() not in column.objects
    assert page.warning_pane.visible


def test_haplotype_page_asks_for_an_individual_id(ds):
    page = GNNHaplotype(datastore=ds)
    column = page.__panel__()
    assert page.plot.__panel__() not in column.objects
    assert page.plot.areas == []


def test_haplotype_page_rejects_an_unknown_individual(ds):
    page = GNNHaplotype(datastore=ds, individual_id=10_000)
    column = page.__panel__()
    assert page.plot.__panel__() not in column.objects
    assert page.individual_id_warning.visible


def test_the_options_of_the_plot_are_in_the_sidebar(ds):
    page = GNNHaplotype(datastore=ds)
    card = page.sidebar()
    labels = [getattr(w, "name", None) for w in card[1]]
    assert card[0].name == "Individual id"
    assert labels == ["Window size", "Link x-axes"]


def linked_page(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    page = IGNNPage(datastore=ds)
    page.vbar.__panel__()
    return page, page.geomap.__panel__(), page.vbar.plot.bars


def test_the_page_links_the_map_and_the_bars_by_individual(ds, monkeypatch):
    page, geomap, bars = linked_page(ds, monkeypatch)
    individual = int(geomap.locations.index[0])
    nodes = list(ds.tsm.ts.individual(individual).nodes)
    geomap.highlighted = [individual]
    assert sorted(bars.highlighted) == sorted(nodes)
    assert page.highlight.individuals == [individual]


def test_brushing_one_node_highlights_its_individual_on_the_map(
    ds, monkeypatch
):
    _page, geomap, bars = linked_page(ds, monkeypatch)
    individual = int(geomap.locations.index[0])
    node = ds.tsm.ts.individual(individual).nodes[0]
    bars.highlighted = [int(node)]
    assert geomap.highlighted == [individual]
    assert sorted(bars.highlighted) == sorted(
        ds.tsm.ts.individual(individual).nodes
    )


def test_a_rebuilt_bar_plot_keeps_the_highlight(ds, monkeypatch):
    page, geomap, old = linked_page(ds, monkeypatch)
    individual = int(geomap.locations.index[0])
    geomap.highlighted = [individual]
    page.vbar.plot.sorting = next(iter(ds.selection.names().values()))
    new = page.vbar.plot.bars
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
    bars = VBar(datastore=ds)
    bars.__panel__()
    assert isinstance(bars.plot.bars, StackedBar)
    assert set(bars.plot.bars.data.columns) <= names
    haplotypes = GNNHaplotype(datastore=ds, individual_id=0)
    haplotypes.__panel__()
    assert len(haplotypes.plot.areas) == 2
    page = IGNNPage(datastore=ds)
    assert page.highlight.param.values()["individual_nodes"]
    page.__panel__()


def test_a_set_without_a_row_is_labelled_and_grey(ds_unnamed):
    ds = ds_unnamed
    bars = VBar(datastore=ds)
    bars.__panel__()
    widget = bars.plot.bars
    assert "Set -1" in widget.data.columns
    assert "Set -1" in widget.data.index.get_level_values("sample set")
    assert widget.param.values()["colors"]["Set -1"] == NO_COLOR
    page = GNNHaplotype(datastore=ds, individual_id=0)
    page.__panel__()
    area = page.plot.areas[0]
    assert "Set -1" in area.data.columns
    assert area.param.values()["colors"]["Set -1"] == NO_COLOR


def test_a_rename_is_shown_when_the_page_is_shown_again(ds):
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.rename_sample_set(first, "Renamed")
    page = VBar(datastore=ds)
    page.__panel__()
    assert "Renamed" in page.plot.bars.data.columns
    assert "Renamed" in page.plot.bars.colors


def test_the_bar_plot_is_unlinked_when_the_warning_replaces_it(
    ds, monkeypatch
):
    page, geomap, bars = linked_page(ds, monkeypatch)
    use_sample_sets(ds, monkeypatch, {})
    assert page.vbar.__panel__()[0] is page.vbar.warning_pane
    assert page.vbar.plot.bars is None
    individual = int(geomap.locations.index[0])
    geomap.highlighted = [individual]
    assert bars.highlighted == []  # the old plot no longer follows
    # A linked plot would clear the model. Both assignments change the
    # value: setting the value it already has notifies nobody.
    bars.highlighted = [int(ds.tsm.ts.individual(individual).nodes[0])]
    bars.highlighted = []
    assert page.highlight.individuals == [individual]


def test_the_bar_view_shows_the_caption_of_the_plot_once(ds):
    page = VBar(datastore=ds)
    captions = [
        pane.object
        for pane in page.__panel__().select(pn.pane.Markdown)
        if pane.object.startswith("**GNN bar plot**")
    ]
    assert captions == [BAR_TEXT]


def test_vbar_page_names_an_individual_without_a_name(tsm):
    individuals_table, sample_sets_table = datastore.make_tables(tsm)
    first = individuals_table.table.index[0]
    table = individuals_table.table
    table["name"] = table["name"].astype(object)
    table.loc[first, "name"] = None
    store = datastore.DataStore(
        tsm=tsm,
        individuals_table=individuals_table,
        sample_sets_table=sample_sets_table,
    )
    names = VBar(datastore=store).individual_names()
    assert names[first] == f"individual {first}"
    assert all(names.values())


def show_in_browser(page):
    """Render a page as a browser that shows it does."""
    layout = page.__panel__()
    layout.get_root()
    return layout


def first_set(ds):
    return next(iter(ds.selection.sample_sets_of()))


def move_an_individual(ds):
    """Move the individual of the first sample of the first set to the next.

    Returns:
        The ids of the two sets and the node that moved.
    """
    sets = ds.selection.sample_sets_of()
    first, second = list(sets)[:2]
    node = sets[first][0]
    individual = int(ds.tsm.ts.node(node).individual)
    ds.selection.assign(individual, second)
    return first, second, node


def count_builds(plot):
    builds = []
    original = plot._build
    plot._build = lambda: builds.append(1) or original()
    return builds


def make_shown_page(page_class, ds):
    if page_class is GNNHaplotype:
        page = GNNHaplotype(datastore=ds, individual_id=0)
    else:
        page = page_class(datastore=ds)
    show_in_browser(page)
    return page


@pytest.mark.parametrize("page_class", [VBar, GNNHaplotype])
def test_a_shown_page_follows_a_new_colour(ds, page_class):
    page = make_shown_page(page_class, ds)
    key = first_set(ds)
    name = ds.selection.names()[key]
    ds.selection.recolor_sample_set(key, "#123456")
    assert page.plot.colors[name] == "#123456"
    widgets = [page.plot.bars] if page_class is VBar else page.plot.areas
    for widget in widgets:
        assert widget.colors[name] == "#123456"


@pytest.mark.parametrize("page_class", [VBar, GNNHaplotype])
def test_a_shown_page_follows_a_new_name(ds, page_class):
    page = make_shown_page(page_class, ds)
    ds.selection.rename_sample_set(first_set(ds), "Renamed")
    assert "Renamed" in page.plot.names.values()
    widgets = [page.plot.bars] if page_class is VBar else page.plot.areas
    for widget in widgets:
        assert "Renamed" in widget.data.columns


@pytest.mark.parametrize("page_class", [VBar, GNNHaplotype])
def test_a_shown_page_follows_a_moved_individual(ds, page_class):
    page = make_shown_page(page_class, ds)
    first, second, node = move_an_individual(ds)
    assert node not in page.plot.sample_sets[first]
    assert node in page.plot.sample_sets[second]


@pytest.mark.parametrize("page_class", [VBar, GNNHaplotype])
def test_a_page_that_is_not_shown_is_not_drawn_on_a_change(ds, page_class):
    if page_class is GNNHaplotype:
        page = GNNHaplotype(datastore=ds, individual_id=0)
    else:
        page = page_class(datastore=ds)
    page.__panel__()  # made, but no browser shows it
    key = first_set(ds)
    name = ds.selection.names()[key]
    builds = count_builds(page.plot)
    colors = dict(page.plot.colors)
    ds.selection.rename_sample_set(key, "Renamed")
    ds.selection.recolor_sample_set(key, "#123456")
    assert builds == []
    assert page.plot.colors == colors  # not given the new colour
    page.__panel__()  # shown now: it follows the selection
    assert builds == [1]
    assert page.plot.colors["Renamed"] == "#123456"
    assert name not in page.plot.colors


@pytest.mark.parametrize("page_class", [VBar, GNNHaplotype])
def test_a_page_is_left_alone_after_it_is_hidden(ds, page_class):
    page = (
        GNNHaplotype(datastore=ds, individual_id=0)
        if page_class is GNNHaplotype
        else page_class(datastore=ds)
    )
    holder = pn.Column(page)
    holder.get_root()
    builds = count_builds(page.plot)
    ds.selection.rename_sample_set(first_set(ds), "First")
    assert builds == [1]  # shown: drawn
    holder[:] = [pn.pane.Markdown("another page")]
    ds.selection.rename_sample_set(first_set(ds), "Second")
    ds.selection.recolor_sample_set(first_set(ds), "#222222")
    assert builds == [1]  # hidden: left alone
    assert "Second" not in page.plot.names.values()


def test_the_bar_page_keeps_its_link_when_it_follows_a_new_colour(ds):
    highlight = Highlight(
        individual_nodes=individual_nodes(ds.selection.individuals)
    )
    page = VBar(datastore=ds, highlight=highlight)
    show_in_browser(page)
    bars = page.plot.bars
    builds = count_builds(page.plot)
    ds.selection.recolor_sample_set(first_set(ds), "#123456")
    assert builds == []  # restyled, not drawn again
    assert page.plot.bars is bars
    individual = int(ds.selection.individuals.index[0])
    highlight.set([individual])
    assert highlight.nodes() != []
    assert bars.highlighted == highlight.nodes()


def test_the_bar_page_keeps_its_link_when_it_follows_a_new_name(ds):
    highlight = Highlight(
        individual_nodes=individual_nodes(ds.selection.individuals)
    )
    page = VBar(datastore=ds, highlight=highlight)
    show_in_browser(page)
    old_bars = page.plot.bars
    ds.selection.rename_sample_set(first_set(ds), "Renamed")
    assert page.plot.bars is not old_bars  # drawn again
    individual = int(ds.selection.individuals.index[0])
    highlight.set([individual])
    assert page.plot.bars.highlighted == highlight.nodes()


def test_the_haplotype_warning_follows_the_selection(ds):
    page = make_shown_page(GNNHaplotype, ds)
    assert not page.warning_pane.visible
    chosen = list(ds.selection.sample_sets_of())
    ds.selection.choose_sets([])
    assert page.warning_pane.visible
    ds.selection.choose_sets(chosen)
    assert not page.warning_pane.visible
