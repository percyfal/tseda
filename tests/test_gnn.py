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
    assert len(df) == sum(len(nodes) for nodes in sample_sets.values())


def test_haplotype_gnn(hapgnn):
    df = hapgnn.datastore.haplotype_gnn(0)
    print(df)
