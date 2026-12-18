"""Tests for the tree plot, which need no datastore."""

import panel as pn
import pytest

from tseda.compute import tree_index_at
from tseda.plots import TreePlot
from tseda.widgets import TreeView


@pytest.fixture
def plot(three_tree_ts):
    return TreePlot(ts=three_tree_ts)


def count_redraws(plot, monkeypatch):
    redraws = []
    original = plot.view._redraw
    monkeypatch.setattr(
        plot.view, "_redraw", lambda: redraws.append(1) or original()
    )
    return redraws


def test_nothing_is_drawn_without_a_tree_sequence():
    plot = TreePlot()
    assert plot.view.ts is None
    assert list(plot.view.__panel__()) == []
    assert "No samples are highlighted" in plot._highlight_note.object


def test_the_plot_shows_the_first_tree_in_a_tree_view(plot, three_tree_ts):
    assert isinstance(plot.view, TreeView)
    assert plot.view.ts is three_tree_ts
    assert (plot.view.first, plot.view.count) == (0, 1)
    assert plot._trees.visible


def test_the_plot_lays_out_the_trees_the_slider_and_the_caption(plot):
    layout = list(plot.__panel__())
    assert plot._trees in layout
    assert plot.slider in layout
    captions = [p.object for p in layout if isinstance(p, pn.pane.Markdown)]
    assert any(c.startswith("**Local trees**") for c in captions)
    assert not any("Lorem" in c for c in captions)


def test_nodes_are_coloured_and_tracked_as_given(three_tree_ts):
    plot = TreePlot(
        ts=three_tree_ts, colors={0: "#ff0000", 1: "#00ff00"}, tracked=[0]
    )
    assert plot.view.colors == {0: "#ff0000", 1: "#00ff00"}
    assert plot.view.tracked == [0]
    svg = plot.view.tree_svg(0)
    assert ".node.n0 > .sym {fill: #ff0000;" in svg
    assert "stroke: black" in svg


def test_new_colours_tracked_and_highlighted_nodes_redraw(plot):
    plot.param.update(colors={1: "blue"}, tracked=[1], highlighted=[2])
    assert plot.view.colors == {1: "blue"}
    assert plot.view.tracked == [1]
    assert plot.view.highlighted == [2]
    assert "stroke: #ff00ff" in plot.view.tree_svg(0)


def test_a_new_tree_sequence_is_drawn_and_sizes_the_slider(plot):
    import tskit

    other = tskit.Tree.generate_balanced(4, span=40).tree_sequence
    plot.ts = other
    assert plot.view.ts is other
    assert plot.slider.end == 39


def test_the_tree_index_sets_the_first_tree(plot):
    plot.tree_index = 2
    assert plot.view.first == 2


def test_a_position_sets_the_first_tree(plot, three_tree_ts):
    plot.position = 75
    assert plot.view.first == tree_index_at(three_tree_ts, 75) == 1


def test_the_slider_follows_the_first_tree(plot, three_tree_ts):
    plot.tree_index = 2
    assert tree_index_at(three_tree_ts, plot.slider.value) == 2


def test_releasing_the_slider_shows_the_tree_there(plot):
    # `value_throttled` is read-only; this is how the browser sets it.
    plot.slider._process_events({"value": 120, "value_throttled": 120})
    assert plot.view.first == 2
    assert plot.position is None


def test_next_and_previous_move_one_tree(plot):
    plot.tree_index = 1
    plot.next_tree()
    assert plot.view.first == 2
    plot.prev_tree()
    plot.prev_tree()
    assert plot.view.first == 0


def test_the_buttons_do_what_next_and_previous_do(plot):
    plot.param.next.default(plot)
    assert plot.view.first == 1
    plot.param.prev.default(plot)
    assert plot.view.first == 0


def test_previous_stops_at_the_first_tree(plot):
    plot.prev_tree()
    assert plot.view.first == 0


def test_next_stops_at_the_last_tree(plot):
    plot.tree_index = 2
    plot.next_tree()
    assert plot.view.first == 2


def test_next_stops_so_that_all_the_trees_fit(plot):
    plot.num_trees = 2
    plot.tree_index = 1
    plot.next_tree()
    assert plot.view.first == 1


def test_next_continues_from_the_tree_at_the_position(plot):
    plot.position = 75
    plot.next_tree()
    assert plot.view.first == 2
    assert plot.position is None


def test_a_missing_position_shows_a_notice_not_an_error(plot):
    plot.position = 150
    assert plot.position_index_warning.visible
    assert plot._notice.visible
    assert not plot._trees.visible
    plot.position = 10
    assert not plot.position_index_warning.visible
    assert not plot._notice.visible
    assert plot._trees.visible


def test_trees_that_do_not_fit_show_a_notice(plot):
    plot.tree_index = 2
    plot.num_trees = 2
    assert plot._notice.visible
    assert not plot._trees.visible


def test_next_and_previous_recover_from_a_missing_position(plot):
    plot.tree_index = 1
    plot.position = -1
    assert plot._notice.visible
    plot.next_tree()
    assert plot.position is None
    assert plot.view.first == 2
    assert not plot._notice.visible
    plot.position = -1
    plot.prev_tree()
    assert plot.view.first == 1


def test_a_slider_release_that_is_clamped_moves_the_handle(plot):
    plot.num_trees = 2
    plot.tree_index = 1  # the last place where two trees fit
    plot.slider.value = 149  # the handle is in the last tree
    plot.slider._process_events({"value": 149, "value_throttled": 149})
    assert plot.view.first == 1  # no change: it is clamped
    assert plot.slider.value == 50


def test_switching_to_tree_index_keeps_the_tree_that_is_shown(plot):
    plot.position = 75
    assert plot.view.first == 1
    plot.search_by = "Tree Index"
    assert plot.position is None
    assert plot.tree_index == 1
    assert plot.view.first == 1


def test_switching_to_tree_index_ignores_a_missing_position(plot):
    plot.tree_index = 2
    plot.position = -1
    plot.search_by = "Tree Index"
    assert plot.position is None
    assert plot.view.first == 2


def search_card_names(plot):
    return [getattr(item, "name", None) for item in plot.controls[0]]


def test_the_search_card_shows_the_field_of_the_search_method(plot):
    assert "Position" in search_card_names(plot)
    assert "Tree index" not in search_card_names(plot)
    plot.search_by = "Tree Index"
    assert "Tree index" in search_card_names(plot)
    assert "Position" not in search_card_names(plot)
    plot.search_by = "Position"
    assert "Position" in search_card_names(plot)
    assert "Tree index" not in search_card_names(plot)


def test_several_trees_get_the_small_look_and_back(plot):
    plot.num_trees = 3
    assert plot.view.count == 3
    assert (plot.view.width, plot.view.height) == (470, 470)
    assert not plot.view.y_axis
    assert plot.view.pack_unselected
    plot.num_trees = 1
    assert plot.view.count == 1
    assert (plot.view.width, plot.view.height) == (750, 520)
    assert plot.view.y_axis


def test_the_look_is_applied_with_one_redraw(plot, monkeypatch):
    redraws = count_redraws(plot, monkeypatch)
    plot.num_trees = 3
    assert len(redraws) == 1
    assert plot.view.width == 470


def test_a_look_set_at_construction_is_kept(three_tree_ts):
    plot = TreePlot(ts=three_tree_ts, num_trees=2, width=300)
    assert plot.view.count == 2
    assert plot.view.width == 300


def test_an_option_set_after_the_look_overrides_it(plot):
    plot.num_trees = 2
    plot.width = 300
    assert plot.view.width == 300


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("width", 300),
        ("height", 300),
        ("symbol_size", 3),
        ("y_axis", False),
        ("y_ticks", False),
        ("x_axis", True),
        ("sites_mutations", False),
        ("pack_unselected", True),
        ("tree_index", 1),
        ("position", 75),
        ("colors", {0: "red"}),
        ("tracked", [0]),
        ("highlighted", [0]),
        ("node_labels", "{0: 'a'}"),
        ("additional_options", "{'title': 'T'}"),
    ],
)
def test_each_option_alone_redraws_once(plot, monkeypatch, name, value):
    redraws = count_redraws(plot, monkeypatch)
    setattr(plot, name, value)
    assert len(redraws) == 1


def test_a_batched_update_redraws_once(plot, monkeypatch):
    redraws = count_redraws(plot, monkeypatch)
    plot.param.update(width=300, y_axis=False, colors={0: "red"})
    assert len(redraws) == 1


def test_options_are_read_from_the_text_boxes(plot):
    plot.node_labels = "{0: 'first'}"
    plot.additional_options = "{'title': 'My tree'}"
    assert plot.view.node_labels == {0: "first"}
    assert plot.view.extra_options == {"title": "My tree"}
    assert not plot.advanced_warning.visible


def test_unreadable_options_warn_and_are_ignored(plot):
    plot.node_labels = "{0: 'first'}"
    plot.additional_options = "{'title': "
    assert plot.advanced_warning.visible
    assert plot.view.node_labels == {}
    assert plot.view.extra_options == {}


def test_options_that_are_not_dictionaries_warn(plot):
    plot.additional_options = "[1, 2]"
    assert plot.advanced_warning.visible
    assert plot.view.extra_options == {}


def test_options_that_tskit_rejects_warn_and_the_tree_is_still_drawn(plot):
    plot.additional_options = "{'no_such_option': 1}"
    assert plot.advanced_warning.visible
    assert plot.view.extra_options == {}
    assert plot.view.tree_svg(0).startswith("<svg")
    plot.additional_options = "{}"
    assert not plot.advanced_warning.visible


def test_options_that_make_tskit_fail_late_warn_and_are_ignored(plot):
    # With the x axis off, tskit fails on this list only while drawing.
    plot.additional_options = "{'x_axis': True, 'x_regions': [1]}"
    assert plot.advanced_warning.visible
    assert plot.view.extra_options == {}
    assert plot.view.tree_svg(0).startswith("<svg")


@pytest.mark.parametrize("name", ["width", "height"])
def test_a_size_below_one_is_rejected(plot, name):
    with pytest.raises(ValueError, match="at least 1"):
        setattr(plot, name, 0)


def test_packing_is_disabled_without_tracked_samples(three_tree_ts):
    plot = TreePlot(ts=three_tree_ts)
    assert plot._pack_widget.disabled
    plot.tracked = [0]
    assert not plot._pack_widget.disabled
    plot.tracked = []
    assert plot._pack_widget.disabled


def test_highlighted_samples_are_outlined_and_counted(plot):
    plot.highlighted = [0, 1]
    svg = plot.view.tree_svg(0)
    assert svg.count("stroke: #ff00ff") == 2
    assert "2 highlighted samples have a magenta outline" in (
        plot._highlight_note.object
    )


def test_one_highlighted_sample_is_described_in_the_singular(plot):
    plot.highlighted = [0]
    assert "1 highlighted sample has a magenta" in plot._highlight_note.object


def test_highlighted_nodes_that_are_not_samples_are_styled_not_tracked(plot):
    plot.highlighted = [0, 6]  # node 6 is the root
    assert plot.view.highlighted == [0, 6]
    assert "1 highlighted sample has" in plot._highlight_note.object


def test_clearing_the_highlight_updates_the_note(plot):
    plot.highlighted = [0]
    plot.highlighted = []
    assert "No samples are highlighted" in plot._highlight_note.object
    assert "stroke: #ff00ff" not in plot.view.tree_svg(0)


def test_the_highlight_note_is_kept_up_to_date_during_a_notice(plot):
    plot.highlighted = [0]
    plot.tree_index = 3  # no such tree: a notice
    assert plot._notice.visible
    plot.highlighted = []
    assert "No samples are highlighted" in plot._highlight_note.object


def test_the_controls_are_the_same_widgets_each_time(plot):
    assert plot.controls is plot.controls


def test_two_plots_do_not_share_their_widgets(three_tree_ts):
    first, second = TreePlot(ts=three_tree_ts), TreePlot(ts=three_tree_ts)
    first.num_trees = 3
    first.advanced_warning.visible = True
    assert second.num_trees == 1
    assert second.view.count == 1
    assert not second.advanced_warning.visible
    assert first.slider is not second.slider
    assert first.controls is not second.controls
