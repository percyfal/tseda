"""An individual whose nodes are in different populations can be shown."""

import logging

import pytest
import tskit
import tszip

from tseda import app, model, preprocess
from tseda.datastore import make_tables
from tseda.logging import app_logger


@pytest.fixture(scope="module")
def tseda_path_with_mixed_individual(tmp_path_factory):
    """Preprocess the test data after splitting one individual's nodes."""
    ts = tskit.load("tests/data/test.trees")
    tables = ts.dump_tables()
    second_node = ts.individual(0).nodes[1]
    populations = tables.nodes.population
    populations[second_node] = (populations[second_node] + 1) % (
        ts.num_populations
    )
    tables.nodes.population = populations
    directory = tmp_path_factory.mktemp("mixed")
    tszip_path = directory / "mixed.trees.tsz"
    tszip.compress(tables.tree_sequence(), tszip_path)
    output_path = directory / "mixed.trees.tseda"
    preprocess.preprocess(tszip_path, output_path)
    return output_path


def test_the_tables_can_be_made(tseda_path_with_mixed_individual):
    tsm = model.TSModel(tseda_path_with_mixed_individual)
    individuals_table, _ = make_tables(tsm)
    table = individuals_table.table
    first_node = tsm.ts.individual(0).nodes[0]
    expected = tsm.ts.node(first_node).population
    assert table.loc[0, "population"] == expected
    assert table.loc[0, "sample_set_id"] == expected


def test_the_others_keep_their_population(tseda_path_with_mixed_individual):
    tsm = model.TSModel(tseda_path_with_mixed_individual)
    individuals_table, _ = make_tables(tsm)
    table = individuals_table.table
    for ind in tsm.ts.individuals():
        if ind.id != 0:
            assert table.loc[ind.id, "population"] == ind.population


def test_it_is_logged(tseda_path_with_mixed_individual, caplog, monkeypatch):
    tsm = model.TSModel(tseda_path_with_mixed_individual)
    monkeypatch.setattr(app_logger, "propagate", True)
    with caplog.at_level(logging.WARNING, logger=app_logger.name):
        make_tables(tsm)
    assert "1 individuals have nodes in different populations" in caplog.text


def test_the_app_can_be_made(tseda_path_with_mixed_individual):
    tsm = model.TSModel(tseda_path_with_mixed_individual)
    session = app.create_app(tsm)
    assert session.datastore.selection.sample_sets_of()
