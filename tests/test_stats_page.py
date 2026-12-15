"""Tests for the statistics pages."""

import panel as pn
import pytest

from tseda.vpages.stats import MultiwayStats, OnewayStats


def curve_names(layout):
    """Return the names of the curves in a shown plot."""
    return [curve.label for curve in layout[0].object]


@pytest.fixture
def multiway(monkeypatch):
    """Return a function that shows the multiway plot of a store.

    The comparison choice is a widget shared by all pages, so each test
    gets it back as it was.
    """

    def show(ds, comparisons=None):
        page = MultiwayStats(datastore=ds)
        page.set_multichoice_options()
        chosen = comparisons or list(page.comparisons.options)[:1]
        monkeypatch.setattr(page.comparisons, "value", chosen)
        return page.__panel__()

    return show


def test_the_oneway_plot_does_not_read_the_legacy_tables(no_legacy_tables):
    layout = OnewayStats(datastore=no_legacy_tables).__panel__()
    names = set(no_legacy_tables.selection.names().values())
    assert set(curve_names(layout)) <= names
    assert curve_names(layout)


def test_the_multiway_plot_does_not_read_the_legacy_tables(
    no_legacy_tables, multiway
):
    layout = multiway(no_legacy_tables)
    assert isinstance(layout, pn.Column)
    assert curve_names(layout)


def test_a_set_without_a_row_is_labelled_in_the_oneway_plot(ds_unnamed):
    layout = OnewayStats(datastore=ds_unnamed).__panel__()
    assert "Set -1" in curve_names(layout)


def test_a_set_without_a_row_is_labelled_in_the_multiway_plot(
    ds_unnamed, multiway
):
    other = next(
        key for key in ds_unnamed.selection.sample_sets_of() if key != -1
    )
    layout = multiway(ds_unnamed, [f"{other} & -1"])
    name = ds_unnamed.selection.names()[other]
    assert curve_names(layout) == [f"{name}-Set -1"]


def test_the_multiway_options_follow_the_selected_sets(ds):
    page = MultiwayStats(datastore=ds)
    page.set_multichoice_options()
    count = len(ds.selection.sample_sets_of())
    assert len(page.comparisons.options) == count * (count - 1) // 2
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.choose_sets([first])
    page.set_multichoice_options()
    assert page.comparisons.options == []


def test_the_oneway_plot_shows_the_new_name_when_shown_again(ds):
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.rename_sample_set(first, "Renamed")
    layout = OnewayStats(datastore=ds).__panel__()
    assert "Renamed" in curve_names(layout)
