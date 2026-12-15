"""Tests for the population structure pages."""

import panel as pn

from tseda.vpages.structure import GNN, Fst


def populated(ds, count):
    sample_sets = ds.selection.sample_sets_of()
    return {key: sample_sets[key] for key in list(sample_sets)[:count]}


def use_sample_sets(ds, monkeypatch, sample_sets):
    monkeypatch.setattr(
        ds.selection, "sample_sets_of", lambda *a, **k: sample_sets
    )


def test_gnn_page_drops_sample_sets_without_nodes(ds, monkeypatch):
    sample_sets = {**populated(ds, 2), 99: []}
    use_sample_sets(ds, monkeypatch, sample_sets)
    page = GNN(datastore=ds).__panel__()
    element = page[0].object
    names = ds.selection.names()
    expected = sorted(names[key] for key in populated(ds, 2))
    assert list(element.data["row"]) == expected
    assert sorted(element.data["column"]) == expected


def test_gnn_page_warns_if_fewer_than_two_sets_have_nodes(ds, monkeypatch):
    sample_sets = {**populated(ds, 1), 99: []}
    use_sample_sets(ds, monkeypatch, sample_sets)
    page = GNN(datastore=ds).__panel__()
    assert isinstance(page, pn.pane.Alert)


def labels(page):
    """Return the labels of the heatmap in a shown page."""
    data = page[0].object.data
    return set(data["row"]) | set(data["column"])


def test_the_structure_plots_do_not_read_the_legacy_tables(no_legacy_tables):
    names = set(no_legacy_tables.selection.names().values())
    for plot in (GNN, Fst):
        page = plot(datastore=no_legacy_tables).__panel__()
        assert labels(page) <= names


def test_a_set_without_a_row_is_labelled_with_its_id(ds_unnamed):
    for plot in (GNN, Fst):
        page = plot(datastore=ds_unnamed).__panel__()
        assert "Set -1" in labels(page)


def test_a_set_named_like_the_fallback_does_not_stop_the_plots(ds_unnamed):
    first = next(
        key for key in ds_unnamed.selection.sample_sets_of() if key != -1
    )
    ds_unnamed.selection.rename_sample_set(first, "Set -1")
    for plot in (GNN, Fst):
        page = plot(datastore=ds_unnamed).__panel__()
        assert {"Set -1", "Set -1 (no row)"} <= labels(page)


def test_the_plots_show_the_new_name_when_shown_again(ds):
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.rename_sample_set(first, "Renamed")
    for plot in (GNN, Fst):
        assert "Renamed" in labels(plot(datastore=ds).__panel__())
