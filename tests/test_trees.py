"""Tests for the trees page."""

import pytest

from tseda import datastore
from tseda.compute import tree_index_at
from tseda.selection import Highlight, individual_nodes
from tseda.vpages import trees
from tseda.widgets import TreeView


@pytest.fixture
def treespage(ds):
    return trees.TreesPage(datastore=ds)


@pytest.fixture
def tree(ds):
    """A page that has been shown, so that it draws and follows controls."""
    page = trees.Tree(datastore=ds)
    page.__panel__()
    return page


def test_treespage(treespage):
    assert treespage.title == "Trees"
    assert treespage.key == "trees"


def test_nothing_is_drawn_until_the_page_is_shown(ds, monkeypatch):
    # The app builds every page at start-up: a slow or failing draw must
    # not hold up the others.
    calls = []
    monkeypatch.setattr(
        ds.selection, "node_colors", lambda: calls.append(1) or {}
    )
    page = trees.Tree(datastore=ds)
    page.tree_index = 3
    page.num_trees.value = 2
    assert calls == []
    assert page.view.ts is None
    page.__panel__()
    assert page.view.ts is ds.tsm.ts
    assert page.view.first == 3
    assert page.view.count == 2


def test_the_trees_are_drawn_again_when_the_page_is_shown_again(ds, tree):
    for individual in range(3):
        ds.selection.override(individual, False)
    tree.__panel__()
    inds = ds.selection.individuals
    assert not {n for nodes in inds.nodes[:3] for n in nodes} & set(
        tree.view.tracked
    )


def test_the_page_shows_the_first_tree_in_a_tree_view(tree):
    assert isinstance(tree.view, TreeView)
    assert tree.view.first == 0
    assert tree.view.count == 1
    assert tree._trees.visible


def test_nodes_are_coloured_by_their_sample_set(ds):
    colors = ds.selection.node_colors()
    inds = ds.selection.individuals
    palette = ds.selection.sample_sets.color
    for _, ind in inds.iterrows():
        for node in ind.nodes:
            assert colors[node] == palette[ind.sample_set_id]
    assert colors[26] == "#e4ae38"


def test_selected_individuals_are_tracked(ds, tree):
    inds = ds.selection.individuals
    assert tree.view.tracked == ds.selection.selected_nodes()
    for individual in range(3):
        ds.selection.override(individual, False)
    dropped = {n for nodes in inds.nodes[:3] for n in nodes}
    tree._show()
    assert dropped
    assert not dropped & set(tree.view.tracked)
    assert tree.view.colors == ds.selection.node_colors()  # all keep one


def test_without_selected_samples_packing_is_disabled(ds, tree):
    for individual in ds.selection.individuals.index:
        ds.selection.override(individual, False)
    tree._show()
    assert tree.view.tracked == []
    assert tree.pack_unselected.disabled


def test_the_tree_index_sets_the_first_tree(tree):
    tree.tree_index = 5
    assert tree.view.first == 5


def test_a_position_sets_the_first_tree(ds, tree):
    ts = ds.tsm.ts
    tree.position = 500000
    assert tree.view.first == tree_index_at(ts, 500000)


def test_the_slider_follows_the_first_tree(ds, tree):
    ts = ds.tsm.ts
    tree.tree_index = 7
    assert tree_index_at(ts, tree.slider.value) == 7


def test_releasing_the_slider_shows_the_tree_there(ds, tree):
    ts = ds.tsm.ts
    # `value_throttled` is read-only; this is how the browser sets it.
    tree.slider._process_events({"value": 600000, "value_throttled": 600000})
    assert tree.view.first == tree_index_at(ts, 600000)
    assert tree.position is None


def test_next_and_previous_move_one_tree(tree):
    tree.tree_index = 3
    tree.next_tree()
    assert tree.view.first == 4
    tree.prev_tree()
    tree.prev_tree()
    assert tree.view.first == 2


def test_previous_stops_at_the_first_tree(tree):
    tree.prev_tree()
    assert tree.view.first == 0


def test_next_stops_so_that_all_the_trees_fit(ds, tree):
    last = ds.tsm.ts.num_trees - 1
    tree.tree_index = last
    tree.next_tree()
    assert tree.view.first == last


def test_next_continues_from_the_tree_at_the_position(ds, tree):
    ts = ds.tsm.ts
    tree.position = 500000
    tree.next_tree()
    assert tree.view.first == tree_index_at(ts, 500000) + 1
    assert tree.position is None


def test_a_missing_position_shows_a_notice_not_an_error(ds, tree):
    tree.position = int(ds.tsm.ts.sequence_length) + 10
    assert tree.position_index_warning.visible
    assert tree._notice.visible
    assert not tree._trees.visible
    tree.position = 1000
    assert not tree.position_index_warning.visible
    assert not tree._notice.visible
    assert tree._trees.visible


def test_trees_that_do_not_fit_show_a_notice(ds, tree):
    tree.tree_index = ds.tsm.ts.num_trees - 1
    tree.num_trees.value = 2
    assert tree._notice.visible
    assert not tree._trees.visible


def test_several_trees_get_the_small_look_and_back(tree):
    tree.num_trees.value = 3
    assert tree.view.count == 3
    assert (tree.view.width, tree.view.height) == (470, 470)
    assert not tree.view.y_axis
    assert tree.view.pack_unselected
    tree.num_trees.value = 1
    assert tree.view.count == 1
    assert (tree.view.width, tree.view.height) == (750, 520)
    assert tree.view.y_axis


def test_the_look_is_applied_with_one_redraw(tree, monkeypatch):
    redraws = []
    original = tree.view._redraw
    monkeypatch.setattr(
        tree.view, "_redraw", lambda: redraws.append(1) or original()
    )
    tree.num_trees.value = 3
    assert len(redraws) == 1
    assert tree.view.width == 470


def test_options_are_read_from_the_text_boxes(tree):
    tree.node_labels = "{0: 'first'}"
    tree.additional_options = "{'title': 'My tree'}"
    assert tree.view.node_labels == {0: "first"}
    assert tree.view.extra_options == {"title": "My tree"}
    assert not tree.advanced_warning.visible


def test_unreadable_options_warn_and_are_ignored(tree):
    tree.node_labels = "{0: 'first'}"
    tree.additional_options = "{'title': "
    assert tree.advanced_warning.visible
    assert tree.view.node_labels == {}
    assert tree.view.extra_options == {}


def test_options_that_are_not_dictionaries_warn(tree):
    tree.additional_options = "[1, 2]"
    assert tree.advanced_warning.visible
    assert tree.view.extra_options == {}


def test_options_that_tskit_rejects_warn_and_the_tree_is_still_drawn(tree):
    tree.additional_options = "{'no_such_option': 1}"
    assert tree.advanced_warning.visible
    assert tree.view.extra_options == {}
    assert tree.view.tree_svg(0).startswith("<svg")
    tree.additional_options = "{}"
    assert not tree.advanced_warning.visible


def test_two_pages_do_not_share_their_controls(ds):
    first, second = trees.Tree(datastore=ds), trees.Tree(datastore=ds)
    first.num_trees.value = 3
    assert second.num_trees.value == 1
    assert second.view.count == 1


def test_the_page_lays_out_the_view_and_the_controls(tree):
    layout = tree.__panel__()
    assert tree._trees in list(layout)
    assert tree.slider in list(layout)


def test_an_individual_without_a_population_does_not_stop_the_page(tsm):
    individuals_table, sample_sets_table = datastore.make_tables(tsm)
    first = individuals_table.table.index[0]
    nodes = list(individuals_table.table.loc[first, "nodes"])
    assert nodes
    individuals_table.table.loc[first, ["population", "sample_set_id"]] = -1
    ds = datastore.DataStore(
        tsm=tsm,
        individuals_table=individuals_table,
        sample_sets_table=sample_sets_table,
    )
    page = trees.Tree(datastore=ds)
    page.__panel__()
    colors = ds.selection.node_colors()
    assert not set(nodes) & set(colors)
    assert page.view.colors == colors
    assert page.view.tree_svg(0).startswith("<svg")


def test_next_and_previous_recover_from_a_missing_position(ds, tree):
    tree.tree_index = 4
    tree.position = -1
    assert tree._notice.visible
    tree.next_tree()
    assert tree.position is None
    assert tree.view.first == 5
    assert not tree._notice.visible
    tree.position = -1
    tree.prev_tree()
    assert tree.view.first == 4


def test_a_slider_release_that_is_clamped_moves_the_handle(ds, tree):
    ts = ds.tsm.ts
    tree.num_trees.value = 2
    last_first = ts.num_trees - 2
    start = int(ts.breakpoints(as_array=True)[last_first])
    end = int(ts.sequence_length) - 1
    tree.tree_index = last_first
    tree.slider.value = end  # the handle is in the last tree
    tree.slider._process_events({"value": end, "value_throttled": end})
    assert tree.view.first == last_first  # no change: it is clamped
    assert tree.slider.value == start


def test_switching_to_tree_index_keeps_the_tree_that_is_shown(ds, tree):
    ts = ds.tsm.ts
    tree.tree_index = 0
    tree.position = 500000
    shown = tree.view.first
    assert shown != 0
    try:
        tree.search_by.value = "Tree Index"
        tree.update_sidebar()
    finally:
        tree.search_by.value = "Position"
    assert tree.position is None
    assert tree.tree_index == shown
    assert tree.view.first == shown
    assert shown == tree_index_at(ts, 500000)


def test_switching_to_tree_index_ignores_a_missing_position(ds, tree):
    tree.tree_index = 6
    tree.position = -1
    try:
        tree.search_by.value = "Tree Index"
        tree.update_sidebar()
    finally:
        tree.search_by.value = "Position"
    assert tree.position is None
    assert tree.view.first == 6


@pytest.mark.parametrize("name", ["width", "height"])
def test_a_size_below_one_is_rejected(tree, name):
    with pytest.raises(ValueError, match="at least 1"):
        setattr(tree, name, 0)


def test_options_that_make_tskit_fail_late_warn_and_are_ignored(tree):
    # With the x axis off, tskit fails on this list only while drawing.
    tree.additional_options = "{'x_axis': True, 'x_regions': [1]}"
    assert tree.advanced_warning.visible
    assert tree.view.extra_options == {}
    assert tree.view.tree_svg(0).startswith("<svg")


def test_a_selection_change_does_not_draw_the_hidden_page(
    ds, tree, monkeypatch
):
    # The page reads the tables each time it is shown. Redrawing on a
    # change would also draw while another page is open.
    redraws = []
    original = tree.view._redraw
    monkeypatch.setattr(
        tree.view, "_redraw", lambda: redraws.append(1) or original()
    )
    ds.selection.override(0, False)
    assert redraws == []


def test_the_page_reads_the_selection_not_the_legacy_tables(
    no_legacy_tables,
):
    page = trees.Tree(datastore=no_legacy_tables)
    page.__panel__()
    assert page.view.tracked == no_legacy_tables.selection.selected_nodes()
    assert page.view.colors == no_legacy_tables.selection.node_colors()


def shown_again(page):
    """Show the page again, as the app does when it is selected."""
    page.__panel__()
    return page.view


def test_a_page_that_is_shown_again_follows_each_kind_of_change(ds, tree):
    selection = ds.selection
    assert shown_again(tree).colors == selection.node_colors()
    selection.override(0, False)
    assert 0 not in shown_again(tree).tracked
    set_id = int(selection.individuals.sample_set_id[1])
    selection.recolor_sample_set(set_id, "#123456")
    colors = shown_again(tree).colors
    assert colors == selection.node_colors()
    assert "#123456" in colors.values()
    selection.rename_sample_set(set_id, "Renamed")  # no effect on the trees
    assert shown_again(tree).colors == colors
    new = selection.add_sample_set("Added")
    selection.assign(1, new)
    new_color = selection.sample_sets.color[new]
    nodes = list(selection.individuals.nodes[1])
    assert {shown_again(tree).colors[n] for n in nodes} == {new_color}
    selection.remove_sample_set(new)
    assert {shown_again(tree).colors[n] for n in nodes} == {"#123456"}
    selection.choose_sets([])
    assert shown_again(tree).tracked == []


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


def test_without_a_highlight_nothing_is_highlighted(tree):
    assert tree.highlight is None
    assert tree.view.highlighted == []
    assert "No samples are highlighted" in tree._highlight_note.object
    tree.clear_highlighted()  # nothing to clear, and no error


def test_the_trees_page_shares_the_highlight_it_is_given(ds, highlight):
    page = trees.TreesPage(datastore=ds, highlight=highlight)
    assert page.data.highlight is highlight


def test_highlighted_samples_are_outlined_when_the_page_is_shown(
    ds, highlight, linked
):
    nodes = list(ds.tsm.ts.individual(2).nodes)
    highlight.set([2])
    linked.__panel__()
    assert linked.view.highlighted == nodes
    svg = linked.view.tree_svg(0)
    for node in nodes:
        assert f".node.n{node} > .sym {{" in svg
    assert svg.count("stroke: #ff00ff") == len(nodes)
    assert "2 highlighted samples have a magenta outline" in (
        linked._highlight_note.object
    )


def test_other_controls_keep_the_highlight(highlight, linked):
    highlight.set([2])
    linked.__panel__()
    shown = list(linked.view.highlighted)
    linked.next_tree()
    linked.num_trees.value = 2
    assert linked.view.highlighted == shown


def test_a_change_of_the_highlight_does_not_draw_the_hidden_page(
    highlight, linked, monkeypatch
):
    redraws = []
    original = linked.view._redraw
    monkeypatch.setattr(
        linked.view, "_redraw", lambda: redraws.append(1) or original()
    )
    highlight.set([2, 3])
    highlight.set([])
    assert redraws == []


def test_clearing_removes_the_highlight_everywhere(highlight, linked):
    highlight.set([2, 3])
    linked.__panel__()
    assert linked.view.highlighted
    linked.param.clear.default(linked)  # what the button does
    assert highlight.individuals == []
    assert linked.view.highlighted == []
    assert "No samples are highlighted" in linked._highlight_note.object
    assert "stroke: #ff00ff" not in linked.view.tree_svg(0)


def test_the_sidebar_has_a_clear_button(linked):
    card = linked.update_sidebar()[0]
    assert any(
        getattr(item, "name", None) == "Clear highlight" for item in card
    )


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
    assert page.view.highlighted == [*samples, internal]
    assert "2 highlighted samples have" in page._highlight_note.object


def test_one_highlighted_sample_is_described_in_the_singular(
    ds, highlight, linked
):
    highlight.individual_nodes = {2: [int(ds.tsm.ts.individual(2).nodes[0])]}
    highlight.set([2])
    linked.__panel__()
    assert (
        "1 highlighted sample has a magenta" in linked._highlight_note.object
    )


def test_clearing_updates_the_note_when_the_tree_does_not_exist(
    ds, highlight, linked
):
    highlight.set([2])
    linked.__panel__()
    assert "highlighted" in linked._highlight_note.object
    linked.tree_index = ds.tsm.ts.num_trees  # no such tree: a notice
    assert linked._notice.visible
    linked.clear_highlighted()
    assert "No samples are highlighted" in linked._highlight_note.object
