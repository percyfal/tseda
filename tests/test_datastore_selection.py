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


# The creation and editing of sample sets is a view of `Selection` since
# Step 5 C2b and is tested in `tests/test_sample_sets_table.py`.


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
