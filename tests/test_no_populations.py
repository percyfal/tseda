"""A file without populations and individuals can be opened (issue #21)."""

import tskit
import tszip
from pytest import fixture

from tseda import app, model, preprocess
from tseda.datastore import make_tables


@fixture(scope="module")
def tseda_path_without_groups(tmp_path_factory):
    """Preprocess the test data after removing populations and individuals."""
    ts = tskit.load("tests/data/test.trees")
    tables = ts.dump_tables()
    tables.individuals.clear()
    tables.nodes.individual = tables.nodes.individual * 0 + tskit.NULL
    tables.populations.clear()
    tables.nodes.population = tables.nodes.population * 0 + tskit.NULL
    directory = tmp_path_factory.mktemp("no_groups")
    tszip_path = directory / "nogroups.trees.tsz"
    tszip.compress(tables.tree_sequence(), tszip_path)
    output_path = directory / "nogroups.trees.tseda"
    preprocess.preprocess(tszip_path, output_path)
    return output_path


def test_the_model_adds_the_defaults(tseda_path_without_groups):
    tsm = model.TSModel(tseda_path_without_groups)
    assert tsm.ts.num_populations == 1
    assert tsm.ts.num_individuals == tsm.ts.num_samples


def test_the_tables_can_be_made(tseda_path_without_groups):
    tsm = model.TSModel(tseda_path_without_groups)
    individuals_table, sample_sets_table = make_tables(tsm)
    sample_sets = sample_sets_table.table
    assert list(sample_sets["name"]) == ["All samples"]
    assert set(individuals_table.table["sample_set_id"]) == {0}


def test_the_app_can_be_made(tseda_path_without_groups):
    tsm = model.TSModel(tseda_path_without_groups)
    session = app.create_app(tsm)
    selection = session.datastore.selection
    assert list(selection.sample_sets["name"]) == ["All samples"]
    assert selection.sample_sets_of() == {
        0: list(range(tsm.ts.num_samples))
    }
