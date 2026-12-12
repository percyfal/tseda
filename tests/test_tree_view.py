"""Tests for the TreeView widget."""

import re
from xml.etree import ElementTree

import panel as pn
import pytest

from tseda.widgets import TreeView


def column_of(widget):
    return widget.__panel__()


def svgs(widget):
    return [
        widget.tree_svg(i)
        for i in range(widget.first, widget.first + widget.count)
    ]


def test_the_tree_is_drawn_with_the_colours_of_the_nodes(three_tree_ts):
    widget = TreeView(ts=three_tree_ts, colors={0: "#ff0000", 1: "#00ff00"})
    svg = widget.tree_svg(0)
    assert svg.startswith("<svg")
    assert ".node.n0 > .sym {fill: #ff0000;}" in svg
    assert ".node.n1 > .sym {fill: #00ff00;}" in svg


def test_tracked_nodes_are_outlined(three_tree_ts):
    svg = TreeView(ts=three_tree_ts, colors={0: "red"}, tracked=[0]).tree_svg(
        0
    )
    assert (
        ".node.n0 > .sym {fill: red; stroke: black; stroke-width: 2px;}" in svg
    )


def test_highlighted_nodes_are_outlined_in_red(three_tree_ts):
    widget = TreeView(ts=three_tree_ts, tracked=[0], highlighted=[0, 1])
    svg = widget.tree_svg(0)
    assert ".node.n0 > .sym {stroke: #ff00ff; stroke-width: 3px;}" in svg
    assert ".node.n1 > .sym {stroke: #ff00ff; stroke-width: 3px;}" in svg


def drawn_parents(svg):
    """Read the parent of each node from the nesting of the SVG groups."""
    root = ElementTree.fromstring(svg)
    parents = {child: parent for parent in root.iter() for child in parent}
    drawn = {}
    for group in root.iter("{http://www.w3.org/2000/svg}g"):
        node = node_of(group)
        if node is not None:
            drawn[node] = node_of(parents[group])
    return drawn


def node_of(group):
    for word in group.get("class", "").split():
        if re.fullmatch(r"n\d+", word):
            return int(word[1:])
    return None


def test_the_drawing_has_the_topology_of_the_tree(three_tree_ts):
    widget = TreeView(ts=three_tree_ts)
    for tree in three_tree_ts.trees():
        drawn = drawn_parents(widget.tree_svg(tree.index))
        for node in range(three_tree_ts.num_nodes):
            expected = tree.parent(node)
            assert drawn[node] == (None if expected == -1 else expected)
    # The trees really differ, so the check above can fail.
    assert (
        drawn_parents(widget.tree_svg(0))[1]
        != drawn_parents(widget.tree_svg(1))[1]
    )


def test_nodes_have_no_label_unless_given(three_tree_ts):
    widget = TreeView(ts=three_tree_ts)
    assert ">Sample zero<" not in widget.tree_svg(0)
    widget.node_labels = {0: "Sample zero"}
    assert ">Sample zero<" in widget.tree_svg(0)


def test_sites_and_mutations_can_be_left_out(small_ts):
    widget = TreeView(ts=small_ts)
    assert 'class="mut ' in widget.tree_svg(0)
    widget.sites_mutations = False
    assert 'class="mut ' not in widget.tree_svg(0)


def test_size_and_axes_apply(three_tree_ts):
    widget = TreeView(ts=three_tree_ts, width=300, height=200, y_axis=False)
    svg = widget.tree_svg(0)
    assert 'width="300"' in svg
    assert 'height="200"' in svg
    assert 'class="y-axis"' not in svg
    widget.y_axis = True
    assert 'class="y-axis"' in widget.tree_svg(0)


def test_extra_options_win_over_the_other_parameters(three_tree_ts):
    widget = TreeView(
        ts=three_tree_ts, width=300, extra_options={"size": (400, 250)}
    )
    assert 'width="400"' in widget.tree_svg(0)


def test_bad_extra_options_raise(three_tree_ts):
    widget = TreeView(ts=three_tree_ts)
    with pytest.raises(TypeError):
        widget.extra_options = {"no_such_option": 1}


def test_packing_needs_tracked_samples(three_tree_ts):
    widget = TreeView(ts=three_tree_ts, pack_unselected=True)
    assert widget.tree_svg(0)  # draws without tracked samples


def test_one_tree_has_a_heading(three_tree_ts):
    widget = TreeView(ts=three_tree_ts, first=1)
    heading, drawing = column_of(widget)[0]
    assert "Tree index 1 (position 50 - 99)" in heading.object
    assert drawing.object == widget.tree_svg(1)


def test_several_trees_are_laid_out_two_to_a_row(three_tree_ts):
    widget = TreeView(ts=three_tree_ts, first=0, count=3)
    rows = list(column_of(widget))
    assert [len(row) for row in rows] == [2, 1]
    accordion = rows[1][0]
    assert isinstance(accordion, pn.Accordion)
    assert accordion._names == ["Tree index 2 (position 100 - 149)"]


def test_changing_a_parameter_redraws(three_tree_ts):
    widget = TreeView(ts=three_tree_ts)
    widget.first = 2
    assert "Tree index 2" in column_of(widget)[0][0].object
    widget.param.update(first=0, count=2)
    assert len(list(column_of(widget))) == 1
    widget.colors = {0: "blue"}
    row = column_of(widget)[0]
    assert "fill: blue" in row[0][0].objects[0].object


def test_trees_that_do_not_exist_raise_and_keep_the_old_drawing(
    three_tree_ts,
):
    widget = TreeView(ts=three_tree_ts)
    shown = list(column_of(widget))
    with pytest.raises(ValueError, match="not all in the tree sequence"):
        widget.first = 3
    assert list(column_of(widget)) == shown


def test_no_tree_sequence_draws_nothing():
    widget = TreeView()
    assert len(column_of(widget)) == 0
    with pytest.raises(ValueError, match="needs a tree sequence"):
        widget.tree_svg(0)


def test_widget_renders_as_a_panel_column(three_tree_ts):
    assert isinstance(TreeView(ts=three_tree_ts).__panel__(), pn.Column)


def test_a_tree_that_does_not_exist_is_a_value_error(three_tree_ts):
    widget = TreeView(ts=three_tree_ts)
    with pytest.raises(ValueError, match="does not exist"):
        widget.tree_svg(3)
    with pytest.raises(ValueError, match="does not exist"):
        widget.tree_svg(-1)


def test_fractional_boundaries_are_shown_as_an_interval():
    import tskit

    tables = tskit.Tree.generate_balanced(
        4, span=2.5
    ).tree_sequence.dump_tables()
    tables.sequence_length = 4.0
    widget = TreeView(ts=tables.tree_sequence())
    heading = widget.__panel__()[0][0].object
    assert "position [0, 2.5)" in heading


def test_a_highlighted_sample_is_not_packed_away():
    import tskit

    star = tskit.Tree.generate_star(6).tree_sequence
    kept = TreeView(ts=star, tracked=[0], pack_unselected=True)
    assert 3 not in drawn_parents(kept.tree_svg(0))  # packed with the others
    kept.highlighted = [3]
    assert drawn_parents(kept.tree_svg(0))[3] is not None


def test_a_highlighted_internal_node_is_styled_but_not_tracked(three_tree_ts):
    # tskit rejects a node that is not a sample as a tracked sample.
    widget = TreeView(ts=three_tree_ts, highlighted=[4])
    svg = widget.tree_svg(0)
    assert ".node.n4 > .sym {stroke: #ff00ff; stroke-width: 3px;}" in svg


def test_tracked_nodes_that_are_not_samples_do_not_stop_the_drawing(
    three_tree_ts,
):
    widget = TreeView(ts=three_tree_ts, tracked=[0, 6], highlighted=[5])
    assert widget.tree_svg(0).startswith("<svg")
