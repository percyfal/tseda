"""Tests for the population structure pages."""

import panel as pn

from tseda.vpages.structure import GNN


def populated(ds, count):
    sample_sets = ds.individuals_table.sample_sets()
    return {key: sample_sets[key] for key in list(sample_sets)[:count]}


def use_sample_sets(ds, monkeypatch, sample_sets):
    monkeypatch.setattr(
        ds.individuals_table, "sample_sets", lambda *a, **k: sample_sets
    )


def test_gnn_page_drops_sample_sets_without_nodes(ds, monkeypatch):
    sample_sets = {**populated(ds, 2), 99: []}
    use_sample_sets(ds, monkeypatch, sample_sets)
    page = GNN(datastore=ds).__panel__()
    element = page[0].object
    names = ds.sample_sets_table.names
    expected = sorted(names[key] for key in populated(ds, 2))
    assert list(element.data["row"]) == expected
    assert sorted(element.data["column"]) == expected


def test_gnn_page_warns_if_fewer_than_two_sets_have_nodes(ds, monkeypatch):
    sample_sets = {**populated(ds, 1), 99: []}
    use_sample_sets(ds, monkeypatch, sample_sets)
    page = GNN(datastore=ds).__panel__()
    assert isinstance(page, pn.pane.Alert)
