"""Tests for the iGNN page."""

import json

import panel as pn

from tseda.vpages.ignn import GNNHaplotype, VBar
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


def test_vbar_page_hover_details_belong_to_the_sample(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    ts = ds.tsm.ts
    details = VBar(datastore=ds).__panel__().details
    for node in (3, 6):
        individual = ts.node(node).individual
        # Nodes and individuals are numbered differently (two nodes each).
        assert node != individual
        expected = json.loads(ts.individual(individual).metadata)["SM"]
        row = details.xs(node, level="sample").iloc[0]
        assert row["individual"] == individual
        assert row["name"] == expected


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


def test_vbar_page_sort_options_are_the_plotted_sample_sets(ds, monkeypatch):
    # An unselected set, or one without nodes, cannot be a sort column.
    sample_sets = {**populated(ds, 1), 99: []}
    use_sample_sets(ds, monkeypatch, sample_sets)
    page = VBar(datastore=ds)
    plotted = [ds.sample_sets_table.names[key] for key in populated(ds, 1)]
    page.__panel__()
    assert page.param.sorting.objects == ["", *plotted]


def test_vbar_page_clears_a_sort_choice_that_is_no_longer_plotted(
    ds, monkeypatch
):
    names = ds.sample_sets_table.names
    first, second = list(populated(ds, 2))
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    page = VBar(datastore=ds)
    page.sorting = names[second]
    assert page.__panel__().sort_by == names[second]
    use_sample_sets(ds, monkeypatch, {first: populated(ds, 2)[first]})
    widget = page.__panel__()
    assert page.sorting is None
    assert widget.sort_by is None
    assert widget.data.columns.tolist() == [names[first]]


def test_vbar_page_colours_by_id_when_names_are_shared(ds, monkeypatch):
    # An unselected set with the same name must not change the colour.
    first, second = list(populated(ds, 2))
    table = ds.sample_sets_table.data.rx.value
    table.loc[second, "name"] = table.loc[first, "name"]
    table.loc[second, "color"] = "#000001"
    use_sample_sets(ds, monkeypatch, {first: populated(ds, 2)[first]})
    widget = VBar(datastore=ds).__panel__()
    name = table.loc[first, "name"]
    assert widget.colors == {name: table.loc[first, "color"]}


def test_vbar_page_sort_direction_is_disabled_without_a_sort_column(
    ds, monkeypatch
):
    use_sample_sets(ds, monkeypatch, populated(ds, 2))
    page = VBar(datastore=ds)
    select = page.sidebar()[1]
    assert select.disabled
    page.sorting = next(iter(ds.sample_sets_table.names.values()))
    assert not select.disabled


def test_haplotype_page_plots_each_haplotype_with_its_own_method(ds):
    page = GNNHaplotype(datastore=ds, individual_id=0)
    column = page.__panel__()
    plots = [
        pane.object.__name__
        for pane in column
        if isinstance(pane, pn.param.ParamMethod)
    ]
    assert plots == ["plot_haplotype0", "plot_haplotype1"]
