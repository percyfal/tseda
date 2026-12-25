import os
import sys

import panel as pn
import param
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
def ds_unnamed(tsm):
    """Return a `DataStore` whose first individual is in set -1.

    That set (no population) has no row in the sample sets table.
    """
    individuals_table, sample_sets_table = datastore.make_tables(tsm)
    first = individuals_table.table.index[0]
    individuals_table.table.loc[first, ["population", "sample_set_id"]] = -1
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


@fixture
def three_tree_ts():
    """Four samples, length 150, and three trees of 50 each.

    The samples pair up differently in each tree: (01|23), (02|13) and
    (03|12). Node 4 and 5 are the pair parents and node 6 is the root.
    """
    tables = tskit.TableCollection(sequence_length=150)
    for _ in range(4):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    for _ in range(2):
        tables.nodes.add_row(time=1)
    tables.nodes.add_row(time=2)
    pairings = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
    for i, (first, second) in enumerate(pairings):
        left, right = 50 * i, 50 * (i + 1)
        for parent, children in ((4, first), (5, second)):
            for child in children:
                tables.edges.add_row(left, right, parent, child)
    for child in (4, 5):
        tables.edges.add_row(0, 150, 6, child)
    tables.sort()
    return tables.tree_sequence()


@fixture
def varied_ts(three_tree_ts):
    """`three_tree_ts` with mutations, so that windows of 50 differ.

    In windows of 50 both the site and the branch statistics of the sets
    (0, 1) and (2, 3) take at least two different values.
    """
    tables = three_tree_ts.dump_tables()
    mutations = [(10, 0), (20, 0), (70, 2), (80, 2), (90, 2), (110, 1)]
    for position, node in mutations:
        site = tables.sites.add_row(position=position, ancestral_state="0")
        tables.mutations.add_row(site=site, node=node, derived_state="1")
    return tables.tree_sequence()


@fixture
def no_legacy_tables(ds, monkeypatch):
    """Return the `ds` whose tables' `table` cannot be read by a page.

    Pages that have moved onto `Selection` must work with this store. The
    tables keep reading their own `table`; code in `tseda.vpages` and
    `tseda.app` that reads it gets an `AssertionError` instead.
    """
    guarded = (datastore.IndividualsTable, datastore.SampleSetsTable)
    read = param.DataFrame.__get__

    def guarded_get(parameter, obj, objtype=None):
        if parameter.name == "table" and isinstance(obj, guarded):
            caller = sys._getframe(1).f_globals.get("__name__", "")
            if caller == "tseda.app" or caller.startswith("tseda.vpages"):
                raise AssertionError(
                    f"{caller} read {type(obj).__name__}.table, a mirror "
                    "kept for the table's own view; it must read "
                    "`datastore.selection`."
                )
        return read(parameter, obj, objtype)

    monkeypatch.setattr(param.DataFrame, "__get__", guarded_get)
    return ds


@fixture
def two_tree_ts():
    """Four samples, two trees of span 50 with different cherries.

    Window [0, 50): (0, 1) and (2, 3) join at time 1, the cherries at 2.
    Window [50, 100): (0, 2) and (1, 3) join at time 1, the cherries at 2.
    Time units are generations.
    """
    tables = tskit.TableCollection(sequence_length=100)
    tables.time_units = "generations"
    for _ in range(4):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    for time in (1, 1, 2, 1, 1, 2):
        tables.nodes.add_row(time=time)
    for left, right, parent, children in [
        (0, 50, 4, (0, 1)),
        (0, 50, 5, (2, 3)),
        (0, 50, 6, (4, 5)),
        (50, 100, 7, (0, 2)),
        (50, 100, 8, (1, 3)),
        (50, 100, 9, (7, 8)),
    ]:
        for child in children:
            tables.edges.add_row(left, right, parent, child)
    tables.sort()
    return tables.tree_sequence()
