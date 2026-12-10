"""Tests for the iGNN page."""

import panel as pn

from tseda.vpages.ignn import VBar
from tseda.widgets import StackedBar


def populated(ds, count):
    sample_sets = ds.individuals_table.sample_sets()
    return {key: sample_sets[key] for key in list(sample_sets)[:count]}


def use_sample_sets(ds, monkeypatch, sample_sets):
    monkeypatch.setattr(
        ds.individuals_table, "sample_sets", lambda *a, **k: sample_sets
    )


def test_vbar_page_draws_a_bar_per_sample_grouped_by_set_name(ds, monkeypatch):
    sample_sets = populated(ds, 2)
    use_sample_sets(ds, monkeypatch, sample_sets)
    widget = VBar(datastore=ds).__panel__()
    assert isinstance(widget, StackedBar)
    names = ds.sample_sets_table.names
    expected = [
        (names[key], node)
        for key, nodes in sample_sets.items()
        for node in nodes
    ]
    assert widget.data.index.tolist() == expected
    assert widget.data.columns.tolist() == [names[key] for key in sample_sets]
    assert widget.details.index.equals(widget.data.index)
    assert list(widget.details.columns) == ["individual", "name"]


def test_vbar_page_colours_follow_the_sample_set_names(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    widget = VBar(datastore=ds).__panel__()
    by_name = ds.sample_sets_table.color_by_name
    for column in widget.data.columns:
        assert widget.colors[column] == by_name[column]


def test_vbar_page_drops_sample_sets_without_nodes(ds, monkeypatch):
    sample_sets = {**populated(ds, 2), 99: []}
    use_sample_sets(ds, monkeypatch, sample_sets)
    widget = VBar(datastore=ds).__panel__()
    names = ds.sample_sets_table.names
    expected = [names[key] for key in populated(ds, 2)]
    assert widget.data.columns.tolist() == expected


def test_vbar_page_sorts_by_the_chosen_sample_set(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    page = VBar(datastore=ds)
    name = next(iter(ds.sample_sets_table.names.values()))
    page.sorting = name
    page.sort_order = "Descending"
    widget = page.__panel__()
    assert widget.sort_by == name
    assert widget.sort_order == "Descending"


def test_vbar_page_warns_if_no_sample_set_has_nodes(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, {99: []})
    assert isinstance(VBar(datastore=ds).__panel__(), pn.pane.Alert)
