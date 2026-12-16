import numpy as np
import pytest

from tseda import datastore
from tseda.selection import all_nodes


@pytest.fixture
def individuals_table(tsm):
    data, _ = datastore.make_tables(tsm)
    return data


def test_datastore_make_tables(tsm):
    individuals_table, sample_sets_table = datastore.make_tables(tsm)
    assert individuals_table is not None
    assert sample_sets_table is not None
    # Before they are attached the tables hold the data of the file.
    assert len(individuals_table.table) == 21
    assert len(sample_sets_table.table) == 6
    individual = individuals_table.table.loc[5]
    assert individual["name"] == "tsk_6"
    assert individual.population == 1
    assert individual.sample_set_id == 1
    assert list(individual.nodes) == [10, 11]
    assert sample_sets_table.table.name[1] == "CHB"


def test_individuals_table(ds):
    selection = ds.selection
    ind = selection.individuals.loc[5]
    assert ind is not None
    assert ind.sample_set_id == 1
    assert ind.population == 1
    assert ind["name"] == "tsk_6"
    assert ind.name == 5
    sample2ind = selection.sample2ind()
    assert sample2ind[ind.nodes[0]] == 5
    assert sample2ind[ind.nodes[1]] == 5
    sample_sets = selection.sample_sets_of()
    assert len(sample_sets) == 6
    assert len(sample_sets[0]) == 12
    np.testing.assert_equal(sample_sets[1], np.arange(0, 12))
    assert len(list(all_nodes(selection.individuals))) == 42


def test_datastore(ds):
    colors = ds.selection.individual_colors()
    assert len(colors) == 21
    # Individuals 0 and 5 are in sample set 1 (CHB), individual 6 in CEU.
    assert colors[0] == colors[5] == "#fb4f2f"
    assert colors[6] == "#2fa1da"
    by_name = ds.selection.color_by_name()
    assert by_name["CHB"] == "#fb4f2f"
    assert by_name["CEU"] == "#2fa1da"
    assert set(by_name) == set(ds.selection.names().values())
