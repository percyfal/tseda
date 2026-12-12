"""Tests for the highlight model."""

import numpy as np
import pandas as pd
import param

from tseda.selection import Highlight, individual_nodes, link_highlight


def make_highlight():
    return Highlight(individual_nodes={0: [0, 1], 3: [6, 7], 5: [10, 11]})


def test_set_sorts_and_drops_repeats():
    highlight = make_highlight()
    highlight.set([5, 0, 5])
    assert highlight.individuals == [0, 5]


def test_set_accepts_numpy_integers():
    highlight = make_highlight()
    highlight.set(np.array([3, 0]))
    assert highlight.individuals == [0, 3]
    assert all(type(i) is int for i in highlight.individuals)


def test_setting_the_same_individuals_notifies_nobody():
    highlight = make_highlight()
    highlight.set([3, 0])
    events = []
    highlight.param.watch(events.append, "individuals")
    highlight.set([0, 3])
    highlight.set_nodes([1, 6])
    assert events == []
    highlight.set([0])
    assert len(events) == 1


def test_nodes_of_the_highlighted_individuals():
    highlight = make_highlight()
    highlight.set([5, 0])
    assert highlight.nodes() == [0, 1, 10, 11]


def test_individuals_without_nodes_give_none():
    highlight = make_highlight()
    highlight.set([0, 4])
    assert highlight.individuals == [0, 4]
    assert highlight.nodes() == [0, 1]


def test_set_nodes_highlights_the_owners():
    highlight = make_highlight()
    highlight.set_nodes([7, 10, 11])
    assert highlight.individuals == [3, 5]


def test_set_nodes_ignores_nodes_without_an_owner():
    highlight = make_highlight()
    highlight.set_nodes([1, 99])
    assert highlight.individuals == [0]
    highlight.set_nodes([])
    assert highlight.individuals == []


def test_models_do_not_share_their_state():
    first, second = make_highlight(), make_highlight()
    first.set([0])
    assert second.individuals == []


class Plot(param.Parameterized):
    highlighted = param.List(default=[])


def link(highlight, plot):
    return link_highlight(
        highlight, plot, Highlight.nodes, Highlight.set_nodes
    )


def test_linking_gives_the_widget_the_current_highlight():
    highlight = make_highlight()
    highlight.set([3])
    plot = Plot()
    link(highlight, plot)
    assert plot.highlighted == [6, 7]


def test_the_model_changes_the_widget_and_back():
    highlight, plot = make_highlight(), Plot()
    link(highlight, plot)
    highlight.set([5])
    assert plot.highlighted == [10, 11]
    plot.highlighted = [6]
    assert highlight.individuals == [3]


def test_two_linked_widgets_settle_after_one_change():
    highlight, first, second = make_highlight(), Plot(), Plot()
    link(highlight, first)
    link(highlight, second)
    events = []
    highlight.param.watch(events.append, "individuals")
    first.highlighted = [1]  # one node of individual 0
    assert highlight.individuals == [0]
    assert second.highlighted == [0, 1]
    assert first.highlighted == [0, 1]
    assert len(events) == 1


def test_an_unlinked_widget_stops_reacting():
    highlight, plot = make_highlight(), Plot()
    unlink = link(highlight, plot)
    unlink()
    highlight.set([0])
    assert plot.highlighted == []
    plot.highlighted = [10]
    assert highlight.individuals == [0]


def test_a_brush_that_keeps_the_individuals_shows_the_model_again():
    highlight, plot = make_highlight(), Plot()
    link(highlight, plot)
    highlight.set([0])
    assert plot.highlighted == [0, 1]
    plot.highlighted = [1]  # brush one node of individual 0
    assert highlight.individuals == [0]
    assert plot.highlighted == [0, 1]


def test_what_the_widget_shows_is_not_reported_back_to_the_model():
    # Individual 4 has no nodes, so the widget cannot show it.
    highlight, plot = make_highlight(), Plot()
    link(highlight, plot)
    highlight.set([0])
    highlight.set([4])
    assert plot.highlighted == []
    assert highlight.individuals == [4]
    highlight.set([0, 4])
    assert plot.highlighted == [0, 1]
    assert highlight.individuals == [0, 4]


def test_individual_nodes_reads_the_nodes_column():
    table = pd.DataFrame(
        {"nodes": [[0, 1], [2, 3], []]}, index=np.array([5, 6, 9])
    )
    nodes = individual_nodes(table)
    assert nodes == {5: [0, 1], 6: [2, 3], 9: []}
    assert all(type(key) is int for key in nodes)


def test_individual_nodes_of_a_real_table(ds):
    nodes = individual_nodes(ds.individuals_table.data.rx.value)
    for individual in (0, 5):
        assert nodes[individual] == list(
            ds.tsm.ts.individual(individual).nodes
        )
