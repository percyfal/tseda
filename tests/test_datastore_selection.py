"""Pin what the selection code does today (roadmap Step 5, PR A).

The `selected` and `sample_set_id` columns of the individuals table and
the sample sets table are the application's selection. Many pages read
them through `IndividualsTable.sample_sets()`, `sample2ind`, `names`,
`color_by_name`, `DataStore.color` and the helpers in `vpages.trees` and
`vpages.ignn`. These tests record the present outputs, including the
order of dictionary keys (it sets legend and colour order) and a few
defects, so that the rewrite to a `Selection` model can show where it
changes behaviour on purpose. When a later step changes one of them, the
test is changed in the same commit and the PR says so.
"""

import pandas as pd
import pytest

from tseda import datastore
from tseda.vpages import ignn, trees

# ---------------------------------------------------------------------------
# Small synthetic tables
# ---------------------------------------------------------------------------
#
# id  nodes    population  sample set  selected
#  0  [0, 1]   1           1           yes
#  1  [2, 3]   0           0           yes
#  2  [4, 5]   1           1           no
#  3  [6, 7]   -1          -1          yes   (no population, not in the table)
#  4  [8, 9]   2           2           no    (every individual of set 2 is off)
#  5  [10]     0           0           yes
#  6  []       2           2           yes   (no nodes)
#
# Sample sets table: 0 = A, 1 = B, 2 = C.


@pytest.fixture
def widgets_reset():
    """Undo what tests do to the widgets that all table instances share.

    `sample_select`, the buttons and the warnings are class attributes, so
    a change in one test would otherwise show up in the next.
    """
    cls = datastore.IndividualsTable
    yield
    cls.sample_select.value = []
    cls.mod_update_button.value = False
    cls.restore_button.value = False
    cls.population_from.value = None
    cls.sample_set_to.value = None
    datastore.SampleSetsTable.sample_set_warning.visible = False


@pytest.fixture
def small(widgets_reset):
    """Return a `DataStore` over the small synthetic tables."""
    individuals = pd.DataFrame(
        {
            "id": range(7),
            "nodes": [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10], []],
            "population": [1, 0, 1, -1, 2, 0, 2],
            "sample_set_id": [1, 0, 1, -1, 2, 0, 2],
            "selected": [True, True, False, True, False, True, True],
            "longitude": [None] * 7,
            "latitude": [None] * 7,
            "name": [f"ind{i}" for i in range(7)],
        }
    )
    sample_sets = pd.DataFrame(
        {
            "sample_set_id": [0, 1, 2],
            "name": ["A", "B", "C"],
            "color": ["#aa0000", "#00aa00", "#0000aa"],
            "predefined": [True, True, True],
        }
    )
    sample_sets_table = datastore.SampleSetsTable(table=sample_sets)
    individuals_table = datastore.IndividualsTable(
        table=individuals, sample_sets_table=sample_sets_table
    )
    return datastore.DataStore(
        tsm=None,
        individuals_table=individuals_table,
        sample_sets_table=sample_sets_table,
    )


def test_sample_sets_keeps_selected_individuals_in_table_order(small):
    # Keys come in the order the sample sets first appear among the
    # individuals (1 before 0, -1 last), not sorted.
    result = small.individuals_table.sample_sets()
    assert list(result) == [1, 0, -1, 2]
    assert result == {1: [0, 1], 0: [2, 3, 10], -1: [6, 7], 2: []}


def test_sample_sets_of_everyone_also_has_unselected_individuals(small):
    result = small.individuals_table.sample_sets(only_selected=False)
    assert list(result) == [1, 0, -1, 2]
    assert result == {
        1: [0, 1, 4, 5],
        0: [2, 3, 10],
        -1: [6, 7],
        2: [8, 9],
    }


def test_a_selected_individual_without_nodes_leaves_an_empty_set(small):
    assert small.individuals_table.sample_sets()[2] == []


def test_sample2ind_maps_every_node_also_of_unselected_individuals(small):
    assert small.individuals_table.sample2ind == {
        0: 0,
        1: 0,
        2: 1,
        3: 1,
        4: 2,
        5: 2,
        6: 3,
        7: 3,
        8: 4,
        9: 4,
        10: 5,
    }


def test_samples_lists_every_node_in_table_order(small):
    nodes = list(small.individuals_table.samples())
    assert nodes == list(range(11))


def test_population_and_sample_set_ids(small):
    table = small.individuals_table
    assert table.get_population_ids() == [-1, 0, 1, 2]
    # The ids of the individuals and of the sample sets table, merged.
    assert table.get_sample_set_ids() == [-1, 0, 1, 2]
    assert small.sample_sets_table.get_ids() == [0, 1, 2]


def test_names_and_colours_by_name(small):
    sample_sets = small.sample_sets_table
    assert sample_sets.names == {0: "A", 1: "B", 2: "C"}
    assert sample_sets.color_by_name == {
        "A": "#aa0000",
        "B": "#00aa00",
        "C": "#0000aa",
    }


def test_datastore_color_is_for_selected_individuals_in_known_sets(small):
    # Individual 3 has no sample set in the sample sets table, so it has
    # no colour; individuals 2, 4 are not selected.
    assert small.color.to_dict() == {
        0: "#00aa00",
        1: "#aa0000",
        5: "#aa0000",
        6: "#0000aa",
    }


def test_node_colors_cover_all_individuals_in_known_sets(small):
    # Selected or not; nodes of individual 3 (set -1) have no entry.
    assert trees.node_colors(small) == {
        0: "#00aa00",
        1: "#00aa00",
        2: "#aa0000",
        3: "#aa0000",
        4: "#00aa00",
        5: "#00aa00",
        8: "#0000aa",
        9: "#0000aa",
        10: "#aa0000",
    }


def test_selected_nodes_are_those_of_selected_individuals(small):
    assert trees.selected_nodes(small) == [0, 1, 2, 3, 6, 7, 10]


def test_populated_sample_sets_drops_sets_without_nodes(small):
    assert ignn.populated_sample_sets(small) == {
        1: [0, 1],
        0: [2, 3, 10],
        -1: [6, 7],
    }


def test_sample_set_colors_fails_for_a_set_missing_from_the_table(small):
    # Known defect (roadmap Step 5, name validation): `names[key]` is
    # strict, so a selected individual without a population breaks the
    # pages that colour by sample set. Change this test when it is fixed.
    sample_sets = ignn.populated_sample_sets(small)
    with pytest.raises(KeyError):
        ignn.sample_set_colors(small, sample_sets)


def test_sample_set_colors_by_name_in_selection_order(small):
    sample_sets = {1: [0, 1], 0: [2, 3, 10]}
    colors = ignn.sample_set_colors(small, sample_sets)
    assert list(colors.items()) == [("B", "#00aa00"), ("A", "#aa0000")]


# ---------------------------------------------------------------------------
# What rendering the individuals table does to the data
# ---------------------------------------------------------------------------


def selected_ids(table):
    data = table.data.rx.value
    return data.index[data.selected].tolist()


def test_choosing_sample_sets_overwrites_the_selected_column(small):
    table = small.individuals_table
    table.sample_select.value = [1]
    table.__panel__()
    # Per-individual choices are lost: individual 2 was off and is now on,
    # and the others are off. Rendering the page is what writes this.
    assert selected_ids(table) == [0, 2]


def test_choosing_no_sample_sets_deselects_everyone(small):
    table = small.individuals_table
    table.sample_select.value = []
    table.__panel__()
    assert selected_ids(table) == []


def test_the_selection_is_not_touched_until_the_table_is_rendered(small):
    table = small.individuals_table
    table.sample_select.value = [1]
    assert selected_ids(table) == [0, 1, 3, 5, 6]


def press(table, button):
    """Click a button while the page renders, as the app does.

    A button's `value` is an event: it is `True` only while the click is
    handled and the page is rendered by that very event, so calling
    `__panel__` afterwards would see `False`.
    """
    watcher = button.param.watch(lambda event: table.__panel__(), "value")
    try:
        button.value = True
    finally:
        button.param.unwatch(watcher)


def offer_choices(table):
    """Fill the selectors the way rendering the page does."""
    table.population_from.options = table.get_population_ids()
    table.sample_set_to.options = table.get_sample_set_ids()
    table.sample_select.options = table.get_sample_set_ids()


def test_reassigning_a_population_changes_the_sample_set_id(small):
    table = small.individuals_table
    offer_choices(table)
    table.sample_select.value = [-1, 0, 1, 2]
    table.population_from.value = 1
    table.sample_set_to.value = 0
    press(table, table.mod_update_button)
    data = table.data.rx.value
    assert data.sample_set_id.tolist() == [0, 0, 0, -1, 2, 0, 2]
    assert data.population.tolist() == [1, 0, 1, -1, 2, 0, 2]
    # sample_sets() follows the new ids; the key 1 is gone.
    assert table.sample_sets(only_selected=False) == {
        0: [0, 1, 2, 3, 4, 5, 10],
        -1: [6, 7],
        2: [8, 9],
    }


def test_restoring_resets_sample_set_ids_to_the_populations(small):
    table = small.individuals_table
    offer_choices(table)
    table.data.rx.value.sample_set_id = 0
    table.sample_select.value = [0]
    press(table, table.restore_button)
    data = table.data.rx.value
    assert data.sample_set_id.tolist() == data.population.tolist()
    # The sets are chosen before the ids are restored, so the choice was
    # applied to the old ids: everyone had set 0.
    assert selected_ids(table) == list(range(7))


def test_the_reassignment_offers_known_sample_set_ids_only(small):
    # The selector offers the ids of the individuals and of the sample
    # sets table, so the page does not offer a set without a row there.
    table = small.individuals_table
    offer_choices(table)
    assert table.sample_set_to.options == [-1, 0, 1, 2]
    assert table.population_from.options == [-1, 0, 1, 2]


def test_a_table_edit_does_not_notify_watchers(small):
    # In-place edits of the frame are not param events: nothing tells a
    # page that the selection changed. Only a new frame does.
    table = small.individuals_table
    seen = []
    table.param.watch(seen.append, "table")
    table.table.loc[0, "selected"] = False
    assert seen == []
    table.table = table.table.copy()
    assert len(seen) == 1


def test_editing_the_combined_table_does_not_reach_the_data(small):
    # The Tabulator of the individuals page shows a merged copy, so a cell
    # edit there (e.g. the `selected` tick) changes the copy only.
    table = small.individuals_table
    combined = table.combine_tables(table.data)
    assert combined.value is not table.table
    combined.value.loc[0, "selected"] = False
    assert table.data.rx.value.loc[0, "selected"]


# ---------------------------------------------------------------------------
# The sample sets table
# ---------------------------------------------------------------------------


def test_a_new_sample_set_gets_the_next_id_and_is_not_predefined(small):
    sample_sets = small.sample_sets_table
    sample_sets.create_sample_set_textinput = "D"
    sample_sets.create_new_sample_set()
    table = sample_sets.data.rx.value
    assert table.index.tolist() == [0, 1, 2, 3]
    assert table.name[3] == "D"
    assert not table.predefined[3]
    assert sample_sets.names[3] == "D"
    assert sample_sets.create_sample_set_textinput is None


def test_a_duplicate_sample_set_name_is_refused_with_a_warning(small):
    sample_sets = small.sample_sets_table
    sample_sets.create_sample_set_textinput = "A"
    sample_sets.create_new_sample_set()
    assert len(sample_sets.data.rx.value) == 3
    assert sample_sets.sample_set_warning.visible


def test_sample_set_names_are_not_checked_for_duplicates_when_edited(small):
    # Only creating a set checks the name; editing a cell does not, so two
    # sets can share a name and `color_by_name` then keeps one of them.
    sample_sets = small.sample_sets_table
    sample_sets.data.rx.value.loc[1, "name"] = "A"
    assert list(sample_sets.names.values()) == ["A", "A", "C"]
    assert sample_sets.color_by_name == {"A": "#00aa00", "C": "#0000aa"}


# ---------------------------------------------------------------------------
# The test data set
# ---------------------------------------------------------------------------


def test_test_data_sample_sets(ds):
    inds = ds.individuals_table
    result = inds.sample_sets()
    # Order of first appearance among the individuals: 1 (CHB) is first.
    assert list(result) == [1, 0, 2, 3, 4, 5]
    assert {key: len(nodes) for key, nodes in result.items()} == {
        1: 12,
        0: 12,
        2: 12,
        3: 2,
        4: 2,
        5: 2,
    }
    assert result[1] == list(range(12))
    assert inds.sample_sets(only_selected=False) == result


def test_test_data_sample2ind_and_samples(ds):
    inds = ds.individuals_table
    assert len(inds.sample2ind) == 42
    assert inds.sample2ind[0] == inds.sample2ind[1] == 0
    assert inds.sample2ind[41] == 20
    assert list(inds.samples()) == list(range(42))


def test_test_data_names_and_colours(ds):
    sample_sets = ds.sample_sets_table
    assert sample_sets.names == {
        0: "CEU",
        1: "CHB",
        2: "YRI",
        3: "chimp",
        4: "gorilla",
        5: "orangutan",
    }
    assert sample_sets.color_by_name == {
        "CEU": "#2fa1da",
        "CHB": "#fb4f2f",
        "YRI": "#e4ae38",
        "chimp": "#6d904f",
        "gorilla": "#8a8a8a",
        "orangutan": "#16bdcf",
    }


def test_test_data_colours_of_individuals_and_nodes(ds):
    assert len(ds.color) == 21
    assert ds.color[0] == "#fb4f2f"  # CHB
    colors = trees.node_colors(ds)
    assert len(colors) == 42
    assert colors[0] == colors[11] == "#fb4f2f"
    assert colors[12] == "#2fa1da"  # CEU
    assert trees.selected_nodes(ds) == list(range(42))


def test_test_data_populated_sample_sets_and_their_colours(ds):
    sample_sets = ignn.populated_sample_sets(ds)
    assert list(sample_sets) == [1, 0, 2, 3, 4, 5]
    colors = ignn.sample_set_colors(ds, sample_sets)
    assert list(colors) == [
        "CHB",
        "CEU",
        "YRI",
        "chimp",
        "gorilla",
        "orangutan",
    ]
