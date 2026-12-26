"""Tests for the trees page: how it feeds the tree plot."""

import panel as pn
import pytest

from tseda.plots import TreePlot
from tseda.selection import Highlight, individual_nodes
from tseda.vpages import trees


@pytest.fixture
def treespage(ds):
    return trees.TreesPage(datastore=ds)


@pytest.fixture
def tree(ds):
    """A page that has been shown, so that its plot has the inputs."""
    page = trees.Tree(datastore=ds)
    page.__panel__()
    return page


@pytest.fixture
def highlight(ds):
    return Highlight(
        individual_nodes=individual_nodes(ds.selection.individuals)
    )


@pytest.fixture
def linked(ds, highlight):
    """A page that has been shown and shares a highlight."""
    page = trees.Tree(datastore=ds, highlight=highlight)
    page.__panel__()
    return page


def test_treespage(treespage):
    assert treespage.title == "Trees"
    assert treespage.key == "trees"


def test_the_page_has_a_tree_plot_and_shows_it(ds):
    page = trees.Tree(datastore=ds)
    assert isinstance(page.plot, TreePlot)
    assert page.__panel__() is page.plot.__panel__()


def test_nothing_is_drawn_until_the_page_is_shown(ds, monkeypatch):
    # The app builds every page at start-up: a slow or failing draw must
    # not hold up the others.
    calls = []
    monkeypatch.setattr(
        ds.selection, "node_colors", lambda: calls.append(1) or {}
    )
    page = trees.Tree(datastore=ds)
    page.plot.tree_index = 3
    page.plot.num_trees = 2
    assert calls == []
    assert page.plot.view.ts is None
    page.__panel__()
    assert page.plot.view.ts is ds.tsm.ts
    assert page.plot.view.first == 3
    assert page.plot.view.count == 2


def test_the_page_gives_the_plot_the_selection(ds, tree):
    selection = ds.selection
    assert tree.plot.ts is ds.tsm.ts
    assert tree.plot.colors == selection.node_colors()
    assert tree.plot.tracked == selection.selected_nodes()
    assert tree.plot.colors[26] == "#e4ae38"


def test_nodes_are_coloured_by_their_sample_set(ds):
    colors = ds.selection.node_colors()
    inds = ds.selection.individuals
    palette = ds.selection.sample_sets.color
    for _, ind in inds.iterrows():
        for node in ind.nodes:
            assert colors[node] == palette[ind.sample_set_id]


def test_selected_individuals_are_tracked_when_the_page_is_shown_again(
    ds, tree
):
    inds = ds.selection.individuals
    for individual in range(3):
        ds.selection.override(individual, False)
    dropped = {n for nodes in inds.nodes[:3] for n in nodes}
    assert dropped & set(tree.plot.tracked)  # not yet: the page is hidden
    tree.__panel__()
    assert not dropped & set(tree.plot.tracked)
    assert tree.plot.view.tracked == tree.plot.tracked
    assert tree.plot.colors == ds.selection.node_colors()  # all keep one


def test_a_selection_change_does_not_draw_the_hidden_page(ds, tree):
    # The page reads the tables each time it is shown. Redrawing on a
    # change would also draw while another page is open.
    before = tree.plot.tracked
    ds.selection.override(0, False)
    assert tree.plot.tracked == before


def test_without_selected_samples_packing_is_disabled(ds, tree):
    for individual in ds.selection.individuals.index:
        ds.selection.override(individual, False)
    tree.__panel__()
    assert tree.plot.tracked == []
    assert tree.plot._pack_widget.disabled


def test_an_individual_without_a_population_does_not_stop_the_page(
    ds_unnamed,
):
    ds = ds_unnamed
    nodes = list(ds.selection.individuals.nodes.iloc[0])
    assert nodes
    page = trees.Tree(datastore=ds)
    page.__panel__()
    colors = ds.selection.node_colors()
    assert not set(nodes) & set(colors)
    assert page.plot.view.colors == colors
    assert page.plot.view.tree_svg(0).startswith("<svg")


def test_the_page_reads_the_selection_not_the_legacy_tables(
    no_legacy_tables,
):
    page = trees.Tree(datastore=no_legacy_tables)
    page.__panel__()
    selection = no_legacy_tables.selection
    assert page.plot.view.tracked == selection.selected_nodes()
    assert page.plot.view.colors == selection.node_colors()


def test_a_page_that_is_shown_again_follows_each_kind_of_change(ds, tree):
    selection = ds.selection

    def shown_again():
        tree.__panel__()
        return tree.plot.view

    assert shown_again().colors == selection.node_colors()
    selection.override(0, False)
    assert 0 not in shown_again().tracked
    set_id = int(selection.individuals.sample_set_id[1])
    selection.recolor_sample_set(set_id, "#123456")
    colors = shown_again().colors
    assert colors == selection.node_colors()
    assert "#123456" in colors.values()
    selection.rename_sample_set(set_id, "Renamed")  # no effect on the trees
    assert shown_again().colors == colors
    new = selection.add_sample_set("Added")
    selection.assign(1, new)
    new_color = selection.sample_sets.color[new]
    nodes = list(selection.individuals.nodes[1])
    assert {shown_again().colors[n] for n in nodes} == {new_color}
    selection.remove_sample_set(new)
    assert {shown_again().colors[n] for n in nodes} == {"#123456"}
    selection.choose_sets([])
    assert shown_again().tracked == []


def test_the_page_keeps_the_options_when_it_is_shown_again(tree):
    tree.plot.param.update(tree_index=4, num_trees=3)
    tree.__panel__()
    assert tree.plot.view.first == 4
    assert tree.plot.view.count == 3


def test_two_pages_do_not_share_their_plot(ds):
    first, second = trees.Tree(datastore=ds), trees.Tree(datastore=ds)
    first.plot.num_trees = 3
    assert second.plot.num_trees == 1
    assert second.plot.view.count == 1


def test_the_sidebar_has_the_controls_and_a_clear_button(tree):
    sidebar = list(tree.sidebar())
    assert tree.plot.controls in sidebar
    assert tree.clear in sidebar
    assert tree.clear.name == "Clear highlight"


def test_the_controls_are_styled_as_sidebar_cards(tree):
    cards = [c for c in tree.plot.controls if hasattr(c, "collapsed")]
    assert len(cards) == 2
    assert all(card.styles for card in cards)


def test_the_trees_page_puts_the_controls_in_its_sidebar(treespage):
    items = list(treespage.sidebar())
    page_sidebar = next(
        item
        for item in items
        if treespage.data.plot.controls in getattr(item, "objects", [])
    )
    assert treespage.data.clear in page_sidebar


def test_without_a_highlight_nothing_is_highlighted(tree):
    assert tree.highlight is None
    assert tree.plot.highlighted == []
    tree.clear_highlighted()  # nothing to clear, and no error


def test_the_trees_page_shares_the_highlight_it_is_given(ds, highlight):
    page = trees.TreesPage(datastore=ds, highlight=highlight)
    assert page.data.highlight is highlight


def test_highlighted_samples_are_outlined_when_the_page_is_shown(
    ds, highlight, linked
):
    nodes = [int(n) for n in ds.tsm.ts.individual(2).nodes]
    highlight.set([2])
    assert linked.plot.highlighted == []  # not yet: the page is hidden
    linked.__panel__()
    assert linked.plot.highlighted == nodes
    svg = linked.plot.view.tree_svg(0)
    for node in nodes:
        assert f".node.n{node} > .sym {{" in svg
    assert svg.count("stroke: #ff00ff") == len(nodes)


def test_other_controls_keep_the_highlight(highlight, linked):
    highlight.set([2])
    linked.__panel__()
    shown = list(linked.plot.view.highlighted)
    linked.plot.next_tree()
    linked.plot.num_trees = 2
    assert linked.plot.view.highlighted == shown


def test_a_change_of_the_highlight_does_not_draw_the_hidden_page(
    highlight, linked, monkeypatch
):
    redraws = []
    original = linked.plot.view._redraw
    monkeypatch.setattr(
        linked.plot.view, "_redraw", lambda: redraws.append(1) or original()
    )
    highlight.set([2, 3])
    highlight.set([])
    assert redraws == []


def test_clearing_removes_the_highlight_everywhere(highlight, linked):
    highlight.set([2, 3])
    linked.__panel__()
    assert linked.plot.view.highlighted
    linked.clear.clicks += 1  # what the button does
    assert highlight.individuals == []
    assert linked.plot.view.highlighted == []
    assert "stroke: #ff00ff" not in linked.plot.view.tree_svg(0)


def test_highlighted_nodes_that_are_not_samples_are_styled_not_tracked(
    ds, highlight
):
    ts = ds.tsm.ts
    internal = int(next(n.id for n in ts.nodes() if not n.is_sample()))
    samples = [int(n) for n in ts.individual(2).nodes]
    highlight.individual_nodes = {2: [*samples, internal]}
    highlight.set([2])
    page = trees.Tree(datastore=ds, highlight=highlight)
    page.__panel__()  # must not raise
    assert page.plot.view.highlighted == [*samples, internal]


def show_in_browser(page):
    """Render the plot of a page, as a browser that shows the page does."""
    layout = page.__panel__()
    layout.get_root()
    return layout


def first_set(ds):
    return int(ds.selection.individuals.sample_set_id.iloc[0])


def count_redraws(page, monkeypatch):
    redraws = []
    original = page.plot.view._redraw
    monkeypatch.setattr(
        page.plot.view, "_redraw", lambda: redraws.append(1) or original()
    )
    return redraws


def test_a_shown_page_follows_a_new_colour(ds):
    page = trees.Tree(datastore=ds)
    show_in_browser(page)
    key = first_set(ds)
    nodes = list(ds.selection.individuals.nodes.iloc[0])
    ds.selection.recolor_sample_set(key, "#123456")
    assert {page.plot.colors[n] for n in nodes} == {"#123456"}
    assert {page.plot.view.colors[n] for n in nodes} == {"#123456"}


def test_a_shown_page_follows_a_moved_individual(ds):
    page = trees.Tree(datastore=ds)
    show_in_browser(page)
    selection = ds.selection
    new = selection.add_sample_set("Added")
    nodes = list(selection.individuals.nodes[1])
    selection.assign(1, new)
    color = selection.sample_sets.color[new]
    assert {page.plot.view.colors[n] for n in nodes} == {color}
    assert page.plot.view.colors == selection.node_colors()
    assert page.plot.tracked == selection.selected_nodes()


def test_a_page_that_is_not_shown_is_not_drawn_on_a_change(ds, monkeypatch):
    page = trees.Tree(datastore=ds)
    page.__panel__()  # made, but no browser shows it
    redraws = count_redraws(page, monkeypatch)
    ds.selection.recolor_sample_set(first_set(ds), "#123456")
    assert redraws == []
    page.__panel__()  # shown now: it follows the selection
    assert redraws == [1]
    assert "#123456" in page.plot.view.colors.values()


def test_a_page_is_left_alone_after_it_is_hidden(ds, monkeypatch):
    page = trees.Tree(datastore=ds)
    holder = pn.Column(page)
    holder.get_root()
    redraws = count_redraws(page, monkeypatch)
    ds.selection.recolor_sample_set(first_set(ds), "#111111")
    assert redraws == [1]  # shown: drawn
    holder[:] = [pn.pane.Markdown("another page")]
    ds.selection.recolor_sample_set(first_set(ds), "#222222")
    assert redraws == [1]  # hidden: left alone
    assert "#222222" not in page.plot.view.colors.values()


def test_a_shown_page_keeps_its_position_and_options(ds):
    page = trees.Tree(datastore=ds)
    page.plot.tree_index = 3
    page.plot.num_trees = 2
    show_in_browser(page)
    ds.selection.recolor_sample_set(first_set(ds), "#123456")
    assert page.plot.view.first == 3
    assert page.plot.view.count == 2
    assert "#123456" in page.plot.view.colors.values()


def test_a_shown_page_keeps_the_highlight(ds, highlight):
    page = trees.Tree(datastore=ds, highlight=highlight)
    show_in_browser(page)
    highlight.set([2, 3])
    page.plot.highlighted = [int(n) for n in highlight.nodes()]
    ds.selection.recolor_sample_set(first_set(ds), "#123456")
    assert highlight.nodes() != []
    assert page.plot.highlighted == [int(n) for n in highlight.nodes()]
