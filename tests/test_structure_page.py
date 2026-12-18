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


def labels(page):
    """Return the labels of the heatmap of a page that has been shown."""
    data = page.plot.heatmap.data
    return set(data.index) | set(data.columns)


def shown(plot_class, ds):
    page = plot_class(datastore=ds)
    page.__panel__()
    return page


def test_the_page_gives_the_selection_to_the_plot(ds, monkeypatch):
    sample_sets = populated(ds, 2)
    use_sample_sets(ds, monkeypatch, sample_sets)
    names = ds.selection.names()
    expected = {names[key] for key in sample_sets}
    for plot in (GNN, Fst):
        page = plot(datastore=ds)
        assert page.__panel__() is page.plot.__panel__()
        assert page.plot.sample_sets == sample_sets
        assert labels(page) == expected


def test_the_pages_drop_sample_sets_without_nodes(ds, monkeypatch):
    sample_sets = {**populated(ds, 2), 99: []}
    use_sample_sets(ds, monkeypatch, sample_sets)
    names = ds.selection.names()
    expected = {names[key] for key in populated(ds, 2)}
    for plot in (GNN, Fst):
        assert labels(shown(plot, ds)) == expected


def test_the_pages_warn_if_fewer_than_two_sets_have_nodes(ds, monkeypatch):
    sample_sets = {**populated(ds, 1), 99: []}
    use_sample_sets(ds, monkeypatch, sample_sets)
    for plot in (GNN, Fst):
        page = plot(datastore=ds)
        assert isinstance(page.__panel__(), pn.pane.Alert)
        assert page.plot.heatmap is None


def test_the_plots_do_not_read_the_legacy_tables(no_legacy_tables):
    names = set(no_legacy_tables.selection.names().values())
    for plot in (GNN, Fst):
        assert labels(shown(plot, no_legacy_tables)) <= names


def test_a_set_without_a_row_is_labelled_with_its_id(ds_unnamed):
    for plot in (GNN, Fst):
        assert "Set -1" in labels(shown(plot, ds_unnamed))


def test_a_set_named_like_the_fallback_does_not_stop_the_plots(ds_unnamed):
    first = next(
        key for key in ds_unnamed.selection.sample_sets_of() if key != -1
    )
    ds_unnamed.selection.rename_sample_set(first, "Set -1")
    for plot in (GNN, Fst):
        assert {"Set -1", "Set -1 (no row)"} <= labels(shown(plot, ds_unnamed))


def test_the_plots_show_the_new_name_when_shown_again(ds):
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.rename_sample_set(first, "Renamed")
    for plot in (GNN, Fst):
        assert "Renamed" in labels(shown(plot, ds))
