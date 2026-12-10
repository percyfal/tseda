import os

import panel as pn
import tskit
from pytest import fixture

from tseda import datastore, model

dirname = os.path.abspath(os.path.dirname(__file__))

PORT = [6000]


@fixture
def port():
    PORT[0] += 1
    return PORT[0]


@fixture(autouse=True)
def server_cleanup():
    """
    Clean up server state after each test.
    """
    try:
        yield
    finally:
        pn.state.reset()


@fixture
def treesfile():
    return os.path.join(dirname, "data/test.trees")


@fixture
def tszipfile():
    return os.path.join(dirname, "data/test.trees.tsz")


@fixture
def tsbrowsefile():
    return os.path.join(dirname, "data/test.trees.tsbrowse")


@fixture
def tsedafile():
    return os.path.join(dirname, "data/test.trees.tseda")


@fixture
def ts(treesfile):
    return tskit.load(treesfile)


@fixture
def tsm(tsedafile):
    return model.TSModel(tsedafile)


@fixture
def ds(tsm):
    individuals_table, sample_sets_table = datastore.make_tables(tsm)
    return datastore.DataStore(
        tsm=tsm,
        individuals_table=individuals_table,
        sample_sets_table=sample_sets_table,
    )


@fixture
def small_ts():
    """Balanced tree, 8 samples, length 100, with five mutations.

    Sites at 10, 30, 50, 70 and 90 give every window used below at
    least one segregating site, so site-mode statistics are not zero.
    """
    base = tskit.Tree.generate_balanced(8, span=100).tree_sequence
    tables = base.dump_tables()
    for position, node in [(10, 0), (30, 8), (50, 12), (70, 10), (90, 3)]:
        site = tables.sites.add_row(position=position, ancestral_state="0")
        tables.mutations.add_row(site=site, node=node, derived_state="1")
    return tables.tree_sequence()
