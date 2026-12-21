"""Tests for the highlight model."""

import numpy as np
import pandas as pd
import param
import pytest

from tseda.selection import (
    NO_COLOR,
    Highlight,
    all_nodes,
    colors_by_name,
    colors_of,
    drop_empty,
    individual_colors,
    individual_details,
    individual_nodes,
    link_highlight,
    names_of,
    node_colors,
    sample_set_names,
    sample_sets_of,
    sample_to_individual,
    selected_individual_nodes,
)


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
    nodes = individual_nodes(ds.selection.individuals)
    for individual in (0, 5):
        assert nodes[individual] == list(
            ds.tsm.ts.individual(individual).nodes
        )


# ---------------------------------------------------------------------------
# Functions on the individuals and sample sets tables
# ---------------------------------------------------------------------------
#
# id  nodes    sample set  selected
#  0  [0, 1]   1           yes
#  1  [2, 3]   0           yes
#  2  [4, 5]   1           no
#  3  [6, 7]   -1          yes     (not in the sample sets table)
#  4  []       2           yes     (no nodes)


@pytest.fixture
def individuals():
    return pd.DataFrame(
        {
            "nodes": [[0, 1], [2, 3], [4, 5], [6, 7], []],
            "sample_set_id": [1, 0, 1, -1, 2],
            "selected": [True, True, False, True, True],
        }
    )


@pytest.fixture
def sample_sets():
    return pd.DataFrame(
        {
            "name": ["A", "B", "C"],
            "color": ["#a", "#b", "#c"],
        },
        index=pd.Index([0, 1, 2], name="sample_set_id"),
    )


def test_sample_sets_of_selected_keeps_order_of_first_appearance(individuals):
    result = sample_sets_of(individuals)
    assert list(result) == [1, 0, -1, 2]
    assert result == {1: [0, 1], 0: [2, 3], -1: [6, 7], 2: []}


def test_sample_sets_of_everyone_adds_unselected_individuals(individuals):
    assert sample_sets_of(individuals, only_selected=False) == {
        1: [0, 1, 4, 5],
        0: [2, 3],
        -1: [6, 7],
        2: [],
    }


def test_sample_sets_of_an_empty_table_is_empty(individuals):
    assert sample_sets_of(individuals.iloc[:0]) == {}


def test_sample_sets_of_does_not_change_the_table(individuals):
    before = individuals.copy(deep=True)
    sample_sets_of(individuals, only_selected=False)
    pd.testing.assert_frame_equal(individuals, before)


def test_sample_sets_of_accepts_arrays_of_nodes(individuals):
    individuals["nodes"] = [
        np.array(n, dtype=np.int32) for n in individuals.nodes
    ]
    result = sample_sets_of(individuals)
    assert result[1] == [0, 1]
    assert result[0] == [2, 3]


def test_sample_to_individual_uses_the_index(individuals):
    individuals.index = [10, 11, 12, 13, 14]
    assert sample_to_individual(individuals) == {
        0: 10,
        1: 10,
        2: 11,
        3: 11,
        4: 12,
        5: 12,
        6: 13,
        7: 13,
    }


def test_all_nodes_and_selected_nodes(individuals):
    assert all_nodes(individuals) == [0, 1, 2, 3, 4, 5, 6, 7]
    assert selected_individual_nodes(individuals) == [0, 1, 2, 3, 6, 7]
    assert all(type(n) is int for n in selected_individual_nodes(individuals))


def test_names_and_colours_by_name(sample_sets):
    assert sample_set_names(sample_sets) == {0: "A", 1: "B", 2: "C"}
    assert colors_by_name(sample_sets) == {"A": "#a", "B": "#b", "C": "#c"}


def test_colours_by_name_keep_the_last_of_equal_names(sample_sets):
    sample_sets["name"] = ["A", "A", "C"]
    assert colors_by_name(sample_sets) == {"A": "#b", "C": "#c"}


def test_colors_of_looks_up_by_id_in_the_order_given(sample_sets):
    assert list(colors_of([2, 0], sample_sets).items()) == [
        ("C", "#c"),
        ("A", "#a"),
    ]


def test_colors_of_looks_up_by_id_when_names_are_shared(sample_sets):
    # Two sets with one name (a saved description could have them): the
    # colour of a set is its own, not that of the other with the name.
    sample_sets["name"] = ["A", "A", "C"]
    sample_sets["color"] = ["#a", "#b", "#c"]
    assert colors_of([0], sample_sets) == {"A": "#a"}
    assert colors_of([1], sample_sets) == {"A": "#b"}


def test_colors_of_an_id_without_a_row_is_grey_under_a_made_up_name(
    sample_sets,
):
    assert colors_of([0, -1], sample_sets) == {"A": "#a", "Set -1": NO_COLOR}


def test_a_made_up_name_never_equals_the_name_of_another_set(sample_sets):
    sample_sets.loc[0, "name"] = "Set -1"
    names = names_of([0, -1, 2], sample_sets)
    assert names == {0: "Set -1", -1: "Set -1 (no row)", 2: "C"}
    assert len(set(names.values())) == 3


def test_names_of_gives_sets_without_a_row_a_name(sample_sets):
    assert names_of([2, -1, 0], sample_sets) == {
        2: "C",
        -1: "Set -1",
        0: "A",
    }
    assert names_of([], sample_sets) == {}


def test_drop_empty_keeps_order(individuals):
    sets = sample_sets_of(individuals)
    assert list(drop_empty(sets)) == [1, 0, -1]
    assert drop_empty({}) == {}


def test_individual_colors_are_of_selected_individuals(
    individuals, sample_sets
):
    colors = individual_colors(individuals, sample_sets)
    # Individual 2 is not selected; 3 has no sample set row: neutral grey.
    assert colors.to_dict() == {0: "#b", 1: "#a", 3: NO_COLOR, 4: "#c"}
    assert colors.index.tolist() == [0, 1, 3, 4]  # the order of the people
    assert colors.name == "color"


def test_individual_colors_without_a_selected_individual_is_empty(
    individuals, sample_sets
):
    individuals["selected"] = False
    assert individual_colors(individuals, sample_sets).empty


def test_node_colors_cover_unselected_individuals_not_unknown_sets(
    individuals, sample_sets
):
    colors = node_colors(individuals, sample_sets)
    assert colors == {
        0: "#b",
        1: "#b",
        2: "#a",
        3: "#a",
        4: "#b",
        5: "#b",
    }
    assert all(type(n) is int for n in colors)


@pytest.fixture
def people():
    return pd.DataFrame(
        {
            "name": ["tsk_1", None, "", "  ", float("nan")],
            "population": [5, 6, 7, 8, 9],
            "sample_set_id": [1, 0, -1, 2, 1],
        },
        index=[10, 11, 12, 13, 14],
    )


def test_details_name_the_sample_set_of_each_individual(people, sample_sets):
    details = individual_details(people, sample_sets)
    assert details["sample set"].tolist() == ["B", "A", "Set -1", "C", "B"]
    assert details.columns.tolist() == ["name", "sample set", "population"]
    assert details.index.tolist() == people.index.tolist()
    assert details["population"].tolist() == [5, 6, 7, 8, 9]


def test_details_replace_a_missing_name_by_the_individual(people, sample_sets):
    details = individual_details(people, sample_sets)
    # None, empty, blank and NaN all count as missing; a real name is kept.
    assert details["name"].tolist() == [
        "tsk_1",
        "individual 11",
        "individual 12",
        "individual 13",
        "individual 14",
    ]


def test_details_leave_the_input_unchanged(people, sample_sets):
    before = people.copy()
    individual_details(people, sample_sets)
    pd.testing.assert_frame_equal(people, before)


def test_details_of_no_individuals_are_empty(people, sample_sets):
    details = individual_details(people.iloc[:0], sample_sets)
    assert details.empty
    assert details.columns.tolist() == ["name", "sample set", "population"]
