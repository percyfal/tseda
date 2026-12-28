"""Tests for the population structure pages."""

import panel as pn
import pytest

from tseda.plots import PCAPlot
from tseda.plots.pca import NO_PLOT_TEXT
from tseda.vpages.structure import GNN, PCA, Fst, StructurePage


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
        assert page.__panel__()[0] is page.plot.__panel__()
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
        assert isinstance(page.__panel__()[0], pn.pane.Alert)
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


def groups(page):
    """Return the names of the sample sets drawn by a PCA page."""
    return set(page.plot.data()["set"])


def test_the_pca_page_gives_the_selection_to_the_plot(ds, monkeypatch):
    sample_sets = populated(ds, 2)
    use_sample_sets(ds, monkeypatch, sample_sets)
    page = PCA(datastore=ds)
    assert isinstance(page.plot, PCAPlot)
    assert page.__panel__() is page.plot.__panel__()
    assert page.plot.sample_sets == sample_sets
    names = ds.selection.names_of(sample_sets)
    assert page.plot.names == names
    assert page.plot.colors == ds.selection.colors_of(sample_sets)
    assert groups(page) == set(names.values())
    nodes = [node for nodes in sample_sets.values() for node in nodes]
    assert sorted(page.plot.data().index) == sorted(nodes)


def test_the_pca_page_drops_sample_sets_without_nodes(ds, monkeypatch):
    sample_sets = {**populated(ds, 2), 99: []}
    use_sample_sets(ds, monkeypatch, sample_sets)
    page = shown(PCA, ds)
    names = ds.selection.names()
    assert groups(page) == {names[key] for key in populated(ds, 2)}
    assert 99 not in page.plot.sample_sets


def test_the_pca_page_draws_a_single_sample_set(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, populated(ds, 1))
    page = shown(PCA, ds)
    assert page.plot.scatter is not None
    assert len(groups(page)) == 1


def test_the_pca_page_has_a_text_if_there_are_too_few_samples(ds, monkeypatch):
    use_sample_sets(ds, monkeypatch, {99: [], 98: [0]})
    page = PCA(datastore=ds)
    layout = page.__panel__()
    assert page.plot.scatter is None
    texts = [
        pane.object for pane in layout if isinstance(pane, pn.pane.Markdown)
    ]
    assert texts == [NO_PLOT_TEXT]


def test_the_pca_page_follows_the_selection_when_shown_again(ds):
    page = shown(PCA, ds)
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.rename_sample_set(first, "Renamed")
    page.__panel__()
    assert "Renamed" in groups(page)


def test_the_pca_page_labels_a_set_without_a_row_with_its_id(ds_unnamed):
    assert "Set -1" in groups(shown(PCA, ds_unnamed))


def test_the_structure_page_shows_the_pca_and_its_options(ds):
    page = StructurePage(datastore=ds)
    assert isinstance(page.pca, PCA)
    accordion = page.__panel__()[0]
    assert [column.name for column in accordion] == [
        "GNN Cluster Plot",
        "Fst",
        "PCA",
    ]
    cards = [c for c in page.sidebar() if isinstance(c, pn.Card)]
    assert [card.title for card in cards] == [
        "GNN cluster plot options",
        "Fst options",
        "PCA options",
    ]
    for card, plot in zip(
        cards, (page.gnn.plot, page.fst.plot, page.pca.plot), strict=True
    ):
        assert card[0].object is plot
    assert isinstance(cards[2][0], pn.Param)


def colour_of(page, name):
    """Return the colour that the PCA scatter has for a sample set."""
    element = page.plot.scatter.scatter()[name]
    return element.opts.get().kwargs["color"]


def test_the_pca_page_follows_a_new_colour_while_it_is_shown(ds):
    page = PCA(datastore=ds)
    pn.panel(page).get_root()  # what the app does to show the page
    first = next(iter(ds.selection.sample_sets_of()))
    name = ds.selection.names()[first]
    ds.selection.recolor_sample_set(first, "#123456")
    assert page.plot.colors[name] == "#123456"
    assert colour_of(page, name) == "#123456"


def test_the_pca_page_follows_a_new_name_while_it_is_shown(ds):
    page = PCA(datastore=ds)
    pn.panel(page).get_root()
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.rename_sample_set(first, "Renamed")
    assert "Renamed" in groups(page)


def count_builds(page):
    builds = []
    original = page.plot._build
    page.plot._build = lambda: builds.append(1) or original()
    return builds


def test_the_pca_page_does_not_draw_before_it_is_shown(ds):
    page = PCA(datastore=ds)
    page.__panel__()
    builds = count_builds(page)
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.rename_sample_set(first, "Renamed")
    assert builds == []
    page.__panel__()  # shown now: it follows the selection
    assert builds == [1]
    assert page.plot.names[first] == "Renamed"


def test_the_pca_page_does_not_draw_after_it_is_hidden(ds):
    page = PCA(datastore=ds)
    holder = pn.Column(page)
    holder.get_root()
    builds = count_builds(page)
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.rename_sample_set(first, "Renamed 1")
    assert builds == [1]  # shown: drawn
    holder[:] = [pn.pane.Markdown("another page")]
    ds.selection.rename_sample_set(first, "Renamed 2")
    assert builds == [1]  # hidden: left alone
    page.__panel__()  # shown again
    assert builds == [1, 1]
    assert page.plot.names[first] == "Renamed 2"


def show_in_browser(page):
    """Render a page as a browser that shows it does."""
    layout = page.__panel__()
    layout.get_root()
    return layout


def first_set(ds):
    return next(iter(ds.selection.sample_sets_of()))


def count_plot_builds(page):
    builds = []
    original = page.plot._build
    page.plot._build = lambda: builds.append(1) or original()
    return builds


@pytest.mark.parametrize("page_class", [GNN, Fst])
def test_a_shown_page_follows_a_new_name(ds, page_class):
    page = page_class(datastore=ds)
    show_in_browser(page)
    ds.selection.rename_sample_set(first_set(ds), "Renamed")
    assert "Renamed" in page.plot.names.values()
    assert "Renamed" in labels(page)


@pytest.mark.parametrize("page_class", [GNN, Fst])
def test_a_shown_page_follows_a_moved_individual(ds, page_class):
    page = page_class(datastore=ds)
    show_in_browser(page)
    sets = ds.selection.sample_sets_of()
    first, second = list(sets)[:2]
    node = sets[first][0]
    ds.selection.assign(int(ds.tsm.ts.node(node).individual), second)
    assert node not in page.plot.sample_sets[first]
    assert node in page.plot.sample_sets[second]


@pytest.mark.parametrize("page_class", [GNN, Fst])
def test_a_new_colour_does_not_draw_a_shown_page_again(ds, page_class):
    # The matrices have no colours: nothing changes for them.
    page = page_class(datastore=ds)
    show_in_browser(page)
    builds = count_plot_builds(page)
    ds.selection.recolor_sample_set(first_set(ds), "#123456")
    assert builds == []


@pytest.mark.parametrize("page_class", [GNN, Fst])
def test_a_page_that_is_not_shown_is_not_drawn_on_a_change(ds, page_class):
    page = page_class(datastore=ds)
    page.__panel__()  # made, but no browser shows it
    builds = count_plot_builds(page)
    ds.selection.rename_sample_set(first_set(ds), "Renamed")
    assert builds == []
    page.__panel__()  # shown now: it follows the selection
    assert builds == [1]
    assert "Renamed" in labels(page)


@pytest.mark.parametrize("page_class", [GNN, Fst])
def test_a_page_is_left_alone_after_it_is_hidden(ds, page_class):
    page = page_class(datastore=ds)
    holder = pn.Column(page)
    holder.get_root()
    builds = count_plot_builds(page)
    ds.selection.rename_sample_set(first_set(ds), "First")
    assert builds == [1]  # shown: drawn
    holder[:] = [pn.pane.Markdown("another page")]
    ds.selection.rename_sample_set(first_set(ds), "Second")
    assert builds == [1]  # hidden: left alone


def widget_named(holder, name):
    return next(w for w in holder.select(pn.widgets.Widget) if w.name == name)


def test_the_options_in_the_sidebar_drive_the_gnn_and_fst_plots(ds):
    page = StructurePage(datastore=ds)
    cards = [c for c in page.sidebar() if isinstance(c, pn.Card)]
    gnn, fst = cards[0], cards[1]
    widget_named(gnn, "Zscore").value = True
    assert page.gnn.plot.zscore is True
    widget_named(gnn, "Cluster").value = False
    assert page.gnn.plot.cluster is False
    widget_named(fst, "Cluster").value = False
    assert page.fst.plot.cluster is False


def test_the_gnn_and_fst_views_draw_the_dendrogram_by_default(ds):
    page = StructurePage(datastore=ds)
    page.gnn.__panel__()
    page.fst.__panel__()
    assert page.gnn.plot.heatmap.dendrogram is not None
    assert page.fst.plot.heatmap.dendrogram is not None


def test_a_shown_gnn_view_keeps_its_options_when_the_selection_changes(ds):
    page = StructurePage(datastore=ds)
    layout = page.gnn.__panel__()
    layout.get_root()
    page.gnn.plot.zscore = True
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.rename_sample_set(first, "Renamed")
    assert page.gnn.plot.zscore is True
    assert "Renamed" in page.gnn.plot.heatmap.data.columns
