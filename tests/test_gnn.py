import numpy as np
import pytest

from tseda.vpages import ignn


@pytest.fixture
def vbar(ds):
    return ignn.VBar(datastore=ds)


@pytest.fixture
def hapgnn(ds):
    return ignn.GNNHaplotype(datastore=ds)


def test_gnn(vbar):
    sample_sets = vbar.populated_sample_sets()
    df = vbar.gnn(sample_sets)
    names = vbar.datastore.sample_sets_table.names
    focal = [node for nodes in sample_sets.values() for node in nodes]
    expected = vbar.datastore.tsm.ts.genealogical_nearest_neighbours(
        focal, list(sample_sets.values())
    )
    # Values, row labels (set name, node) and column labels all agree.
    np.testing.assert_allclose(df.to_numpy(), expected)
    assert df.index.get_level_values(1).tolist() == focal
    assert df.columns.tolist() == [names[key] for key in sample_sets]


def test_haplotype_gnn(hapgnn):
    df = hapgnn.datastore.haplotype_gnn(0)
    print(df)
