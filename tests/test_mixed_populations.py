"""An individual whose nodes are in different populations can be shown."""

import logging

import pytest
import tskit
import tszip

from tseda import app, model, preprocess
from tseda.datastore import make_tables
from tseda.logging import app_logger


def make_ts_with_a_split_individual():
    """Make four samples in two diploid individuals and two populations.

    Individual 0 has its nodes in different populations: node 0 in
    population 0 and node 1 in population 1. Individual 1 has both in
    population 1.
    """
    tables = tskit.Tree.generate_balanced(4).tree_sequence.dump_tables()
    for _ in range(2):
        tables.populations.add_row()
    for _ in range(2):
        tables.individuals.add_row()
    for node, individual, population in [
        (0, 0, 0),
        (1, 0, 1),
        (2, 1, 1),
        (3, 1, 1),
    ]:
        tables.nodes[node] = tables.nodes[node].replace(
            individual=individual, population=population
        )
    return tables.tree_sequence()


@pytest.fixture(scope="module")
def tseda_path_with_mixed_individual(tmp_path_factory):
    """Preprocess a tree sequence with an individual in two populations."""
    directory = tmp_path_factory.mktemp("mixed")
    tszip_path = directory / "mixed.trees.tsz"
    tszip.compress(make_ts_with_a_split_individual(), tszip_path)
    output_path = directory / "mixed.trees.tseda"
    preprocess.preprocess(tszip_path, output_path)
    return output_path


def test_the_tables_can_be_made(tseda_path_with_mixed_individual):
    tsm = model.TSModel(tseda_path_with_mixed_individual)
    individuals_table, _ = make_tables(tsm)
    table = individuals_table.table
    assert table.loc[0, "population"] == 0
    assert table.loc[0, "sample_set_id"] == 0


def test_the_others_keep_their_population(tseda_path_with_mixed_individual):
    tsm = model.TSModel(tseda_path_with_mixed_individual)
    individuals_table, _ = make_tables(tsm)
    assert individuals_table.table.loc[1, "population"] == 1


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
