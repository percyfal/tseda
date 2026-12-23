"""Pin what a `DataStore` gives the pages (roadmap Step 5, PR A onwards).

The pages read the selected sample sets, their names and colours and the
sample-to-individual map from `DataStore.selection`. These tests record
the outputs for small synthetic tables and for the test data, including
the order of dictionary keys (it sets legend and colour order), so that a
change of behaviour shows up. They began as characterization tests of the
legacy readers of the tables; those readers were removed once every page
had moved onto `Selection`.
"""

import pandas as pd
import pytest

from tseda import datastore
from tseda.selection import NO_COLOR, all_nodes
from tseda.vpages import ignn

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
def small():
    """Return a `DataStore` over the small synthetic tables."""
    individuals = pd.DataFrame(
        {
            "id": range(7),
            "nodes": [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10], []],
            "population": [1, 0, 1, -1, 2, 0, 2],
            "sample_set_id": [1, 0, 1, -1, 2, 0, 2],
            "selected": [True] * 7,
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
    store = datastore.DataStore(
        tsm=None,
        individuals_table=individuals_table,
        sample_sets_table=sample_sets_table,
    )
    # Individuals 2 and 4 are off, as the table above says; the table
    # itself holds no choices, they are made in the selection.
    store.selection.override(2, False)
    store.selection.override(4, False)
    return store


def test_sample_sets_keeps_selected_individuals_in_table_order(small):
    # Keys come in the order the sample sets first appear among the
    # individuals (1 before 0, -1 last), not sorted.
    result = small.selection.sample_sets_of()
    assert list(result) == [1, 0, -1, 2]
    assert result == {1: [0, 1], 0: [2, 3, 10], -1: [6, 7], 2: []}


def test_sample_sets_of_everyone_also_has_unselected_individuals(small):
    result = small.selection.sample_sets_of(only_selected=False)
    assert list(result) == [1, 0, -1, 2]
    assert result == {
        1: [0, 1, 4, 5],
        0: [2, 3, 10],
        -1: [6, 7],
        2: [8, 9],
    }


def test_a_selected_individual_without_nodes_leaves_an_empty_set(small):
    assert small.selection.sample_sets_of()[2] == []


def test_sample2ind_maps_every_node_also_of_unselected_individuals(small):
    assert small.selection.sample2ind() == {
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
    nodes = list(all_nodes(small.selection.individuals))
    assert nodes == list(range(11))


def test_population_and_sample_set_ids(small):
    table = small.individuals_table
    assert list(table.population_from.options.values()) == [-1, 0, 1, 2]
    # The ids of the individuals and of the sample sets table, merged.
    assert list(table.sample_set_to.options.values()) == [-1, 0, 1, 2]
    assert small.sample_sets_table.table.index.tolist() == [0, 1, 2]


def test_names_and_colours_by_name(small):
    assert small.selection.names() == {0: "A", 1: "B", 2: "C"}
    assert small.selection.color_by_name() == {
        "A": "#aa0000",
        "B": "#00aa00",
        "C": "#0000aa",
    }


def test_datastore_color_is_for_selected_individuals(small):
    # Individual 3 has no sample set in the sample sets table, so it gets
    # the neutral colour; individuals 2, 4 are not selected.
    assert small.selection.individual_colors().to_dict() == {
        0: "#00aa00",
        1: "#aa0000",
        3: NO_COLOR,
        5: "#aa0000",
        6: "#0000aa",
    }


def test_node_colors_cover_all_individuals_in_known_sets(small):
    # Selected or not; nodes of individual 3 (set -1) have no entry.
    assert small.selection.node_colors() == {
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
    assert small.selection.selected_nodes() == [0, 1, 2, 3, 6, 7, 10]


def test_populated_sample_sets_drops_sets_without_nodes(small):
    assert ignn.populated_sample_sets(small) == {
        1: [0, 1],
        0: [2, 3, 10],
        -1: [6, 7],
    }


def test_sample_set_colors_of_a_set_missing_from_the_table_is_grey(small):
    sample_sets = ignn.populated_sample_sets(small)
    colors = small.selection.colors_of(sample_sets)
    assert colors["Set -1"] == NO_COLOR
    assert colors["A"] == "#aa0000"


def test_sample_set_colors_by_name_in_selection_order(small):
    sample_sets = {1: [0, 1], 0: [2, 3, 10]}
    colors = small.selection.colors_of(sample_sets)
    assert list(colors.items()) == [("B", "#00aa00"), ("A", "#aa0000")]


# ---------------------------------------------------------------------------
# What rendering the individuals table does to the data
# ---------------------------------------------------------------------------


def test_the_individuals_table_has_no_choices_of_its_own():
    # The tables are the data; what the user chose is made in the
    # selection. A frame with choices would be dropped without a word.
    individuals = pd.DataFrame(
        {
            "id": [0, 1],
            "nodes": [[0], [1]],
            "population": [0, 1],
            "sample_set_id": [1, 1],
            "selected": [True, True],
            "longitude": [None] * 2,
            "latitude": [None] * 2,
            "name": ["a", "b"],
        }
    )
    sample_sets = pd.DataFrame(
        {
            "sample_set_id": [0, 1],
            "name": ["A", "B"],
            "color": ["#aa0000", "#00aa00"],
            "predefined": [True, True],
        }
    )
    sample_sets_table = datastore.SampleSetsTable(table=sample_sets)
    with pytest.raises(ValueError, match="choices of its own"):
        datastore.DataStore(
            tsm=None,
            individuals_table=datastore.IndividualsTable(
                table=individuals, sample_sets_table=sample_sets_table
            ),
            sample_sets_table=sample_sets_table,
        )


def test_the_ids_are_compared_by_value_not_by_type():
    # The same ids stored as int32 and int64 are not a choice.
    individuals = pd.DataFrame(
        {
            "id": [0, 1],
            "nodes": [[0], [1]],
            "population": pd.Series([0, 1], dtype="int32"),
            "sample_set_id": pd.Series([0, 1], dtype="int64"),
            "selected": [True, True],
            "longitude": [None] * 2,
            "latitude": [None] * 2,
            "name": ["a", "b"],
        }
    )
    sample_sets = pd.DataFrame(
        {
            "sample_set_id": [0, 1],
            "name": ["A", "B"],
            "color": ["#aa0000", "#00aa00"],
            "predefined": [True, True],
        }
    )
    sample_sets_table = datastore.SampleSetsTable(table=sample_sets)
    store = datastore.DataStore(
        tsm=None,
        individuals_table=datastore.IndividualsTable(
            table=individuals, sample_sets_table=sample_sets_table
        ),
        sample_sets_table=sample_sets_table,
    )
    assert store.selection.version == 0


# The choosing of sample sets, the reassignment and the restore are done
# through the selection since Step 5 C2c-1: `tests/test_individuals_table.py`.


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


# Cell edits of the page table go to the selection since Step 5 C2c-2:
# `tests/test_individuals_table.py`.


# ---------------------------------------------------------------------------
# The sample sets table
# ---------------------------------------------------------------------------


# The creation and editing of sample sets is a view of `Selection` since
# Step 5 C2b and is tested in `tests/test_sample_sets_table.py`.


# ---------------------------------------------------------------------------
# The test data set
# ---------------------------------------------------------------------------


def test_test_data_sample_sets(ds):
    result = ds.selection.sample_sets_of()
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
    assert ds.selection.sample_sets_of(only_selected=False) == result


def test_test_data_sample2ind_and_samples(ds):
    sample2ind = ds.selection.sample2ind()
    assert len(sample2ind) == 42
    assert sample2ind[0] == sample2ind[1] == 0
    assert sample2ind[41] == 20
    assert list(all_nodes(ds.selection.individuals)) == list(range(42))


def test_test_data_names_and_colours(ds):
    assert ds.selection.names() == {
        0: "CEU",
        1: "CHB",
        2: "YRI",
        3: "chimp",
        4: "gorilla",
        5: "orangutan",
    }
    assert ds.selection.color_by_name() == {
        "CEU": "#2fa1da",
        "CHB": "#fb4f2f",
        "YRI": "#e4ae38",
        "chimp": "#6d904f",
        "gorilla": "#8a8a8a",
        "orangutan": "#16bdcf",
    }


def test_test_data_colours_of_individuals_and_nodes(ds):
    colors = ds.selection.individual_colors()
    assert len(colors) == 21
    assert colors[0] == "#fb4f2f"  # CHB
    colors = ds.selection.node_colors()
    assert len(colors) == 42
    assert colors[0] == colors[11] == "#fb4f2f"
    assert colors[12] == "#2fa1da"  # CEU
    assert ds.selection.selected_nodes() == list(range(42))


def test_test_data_populated_sample_sets_and_their_colours(ds):
    sample_sets = ignn.populated_sample_sets(ds)
    assert list(sample_sets) == [1, 0, 2, 3, 4, 5]
    colors = ds.selection.colors_of(sample_sets)
    assert list(colors) == [
        "CHB",
        "CEU",
        "YRI",
        "chimp",
        "gorilla",
        "orangutan",
    ]
