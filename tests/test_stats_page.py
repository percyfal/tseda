"""Tests for the statistics pages."""

import panel as pn
import pytest

from tseda.plots import MultiwayStatsPlot, OnewayStatsPlot
from tseda.vpages.stats import (
    DensityStats,
    MultiwayStats,
    OnewayStats,
    StatsPage,
)


def curve_names(layout):
    """Return the names of the curves in a shown plot."""
    return [curve.label for curve in layout[0][0][0].object]


def box_names(layout):
    """Return the names of the boxes beside the curves of a shown plot."""
    boxes = layout[0][0][1].object
    return list(dict.fromkeys(boxes.data["series"]))


@pytest.fixture
def multiway():
    """Return a function that shows the multiway plot of a store."""

    def show(ds, comparisons=None):
        page = MultiwayStats(datastore=ds)
        page.__panel__()
        chosen = (
            comparisons or list(page.plot.comparisons.options.values())[:1]
        )
        page.plot.comparisons.value = chosen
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
    layout = multiway(ds_unnamed, [(other, -1)])
    name = ds_unnamed.selection.names()[other]
    assert curve_names(layout) == [f"{name}-Set -1"]


def test_the_multiway_options_follow_the_selected_sets(ds):
    page = MultiwayStats(datastore=ds)
    page.__panel__()
    count = len(ds.selection.sample_sets_of())
    assert len(page.plot.comparisons.options) == count * (count - 1) // 2
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.choose_sets([first])
    assert page.__panel__()[0] is page.sample_select_warning
    assert page.plot.comparisons.options == {}


def test_the_oneway_plot_shows_the_new_name_when_shown_again(ds):
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.rename_sample_set(first, "Renamed")
    layout = OnewayStats(datastore=ds).__panel__()
    assert "Renamed" in curve_names(layout)


def test_the_multiway_page_gives_the_selection_to_its_plot(ds):
    page = MultiwayStats(datastore=ds)
    assert isinstance(page.plot, MultiwayStatsPlot)
    page.__panel__()
    selection = ds.selection
    sample_sets = selection.sample_sets_of()
    assert page.plot.sample_sets == sample_sets
    assert page.plot.names == selection.names_of(sample_sets)


def test_a_choice_redraws_only_the_page_it_was_made_on(ds):
    first = MultiwayStats(datastore=ds)
    second = MultiwayStats(datastore=ds)
    first_layout, second_layout = first.__panel__(), second.__panel__()
    first_choice, second_choice = list(
        first.plot.comparisons.options.values()
    )[:2]

    first.plot.comparisons.value = [first_choice]
    assert second.plot.comparisons.value == []
    assert curve_names(first_layout) == [label_of(ds, first_choice)]
    assert "Select which" in second_layout[0][0].object

    second.plot.comparisons.value = [second_choice]
    assert first.plot.comparisons.value == [first_choice]
    assert curve_names(second_layout) == [label_of(ds, second_choice)]
    assert curve_names(first_layout) == [label_of(ds, first_choice)]


def label_of(ds, comparison):
    """Return the curve label of a comparison, a pair of sample set ids."""
    first, second = comparison
    names = ds.selection.names()
    return f"{names[first]}-{names[second]}"


def test_the_options_show_the_names_of_the_sample_sets(ds):
    page = MultiwayStats(datastore=ds)
    page.__panel__()
    names = ds.selection.names()
    options = page.plot.comparisons.options
    assert options
    for label, (first, second) in options.items():
        assert label == f"{names[first]} & {names[second]}"


def test_the_options_follow_a_renamed_sample_set(ds):
    first, second = list(ds.selection.sample_sets_of())[:2]
    ds.selection.rename_sample_set(first, "Renamed")
    page = MultiwayStats(datastore=ds)
    page.__panel__()
    other = ds.selection.names()[second]
    options = page.plot.comparisons.options
    assert options[f"Renamed & {other}"] == (first, second)


def test_a_chosen_pair_is_drawn_when_the_names_contain_an_ampersand(ds):
    first, second = list(ds.selection.sample_sets_of())[:2]
    ds.selection.rename_sample_set(first, "A & B")
    page = MultiwayStats(datastore=ds)
    page.__panel__()
    other = ds.selection.names()[second]
    page.plot.comparisons.value = [(first, second)]
    assert curve_names(page.__panel__()) == [f"A & B-{other}"]


def test_the_browser_gets_the_new_label_of_a_chosen_renamed_pair(ds):
    first, second = list(ds.selection.sample_sets_of())[:2]
    page = MultiwayStats(datastore=ds)
    page.__panel__()
    comparisons = page.plot.comparisons
    comparisons.value = [(first, second)]
    model = comparisons.get_root()
    old_label = model.value[0]
    ds.selection.rename_sample_set(first, "Renamed")
    page.__panel__()
    other = ds.selection.names()[second]
    assert model.value == [f"Renamed & {other}"] != [old_label]
    assert comparisons.value == [(first, second)]


def test_the_oneway_plot_has_a_box_for_every_curve(ds):
    layout = OnewayStats(datastore=ds).__panel__()
    assert box_names(layout) == curve_names(layout)


def test_the_multiway_plot_has_a_box_for_every_curve(ds, multiway):
    layout = multiway(ds)
    assert box_names(layout) == curve_names(layout)


def stars_in(layout):
    """Return the star layers of the curves of a shown plot."""
    return [layer for layer in layout[0][0][0].object if not layer.label]


def test_the_oneway_page_gives_the_selection_to_its_plot(ds):
    page = OnewayStats(datastore=ds)
    assert isinstance(page.plot, OnewayStatsPlot)
    page.__panel__()
    selection = ds.selection
    sample_sets = selection.sample_sets_of()
    assert page.plot.sample_sets == sample_sets
    assert page.plot.names == selection.names_of(sample_sets)
    assert page.plot.colors == selection.color_by_name()


def test_the_oneway_page_follows_a_changed_selection(ds):
    page = OnewayStats(datastore=ds)
    layout = page.__panel__()
    assert len(curve_names(layout)) > 1
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.choose_sets([first])
    layout = page.__panel__()
    assert curve_names(layout) == [ds.selection.names()[first]]


def test_the_oneway_page_warns_when_no_sample_set_is_selected(ds):
    page = OnewayStats(datastore=ds)
    ds.selection.choose_sets([])
    assert page.__panel__()[0] is page.sample_select_warning


def test_the_oneway_sidebar_shows_the_options_of_the_plot(ds):
    page = OnewayStats(datastore=ds)
    card = page.sidebar()
    options = page.plot.controls[0].widget("statistic")
    assert isinstance(card[0][0], pn.Param)
    assert card[0][1] is page.plot.exclude
    assert list(options.options) == ["Tajimas_D", "diversity"]


def test_the_oneway_page_keeps_the_excluded_sets_when_shown_again(ds):
    page = OnewayStats(datastore=ds)
    page.__panel__()
    keys = list(page.plot.sample_sets)
    page.plot.exclude.value = [keys[0]]
    page.__panel__()
    assert page.plot.excluded == [keys[0]]
    assert curve_names(page.__panel__()) == [
        ds.selection.names()[key] for key in keys[1:]
    ]


def test_the_oneway_page_marks_outliers_when_its_plot_does(ds):
    page = OnewayStats(datastore=ds)
    assert stars_in(page.__panel__()) == []
    page.plot.mark_outliers = True
    assert stars_in(page.__panel__()) != []


def test_the_multiway_page_marks_outliers_when_its_plot_does(ds):
    page = MultiwayStats(datastore=ds)
    page.__panel__()
    page.plot.comparisons.value = list(page.plot.comparisons.options.values())[
        :1
    ]
    assert stars_in(page.__panel__()) == []
    page.plot.mark_outliers = True
    assert stars_in(page.__panel__()) != []


def test_the_multiway_sidebar_shows_the_options_and_the_pairs(ds):
    page = MultiwayStats(datastore=ds)
    card = page.sidebar()
    assert page.plot.comparisons in card[0]
    assert card.title == "Multiway statistics plotting options"


def test_the_pages_have_their_own_plot(ds):
    first, second = OnewayStats(datastore=ds), OnewayStats(datastore=ds)
    first.plot.mark_outliers = True
    assert first.plot is not second.plot
    assert second.plot.mark_outliers is False


def test_the_multiway_pages_have_their_own_plot_and_comparisons(ds):
    first, second = MultiwayStats(datastore=ds), MultiwayStats(datastore=ds)
    assert first.plot is not second.plot
    assert first.plot.comparisons is not second.plot.comparisons


def test_the_density_plot_shows_the_selected_sets_by_name(ds):
    page = DensityStats(datastore=ds)
    layout = page.__panel__()
    names = set(ds.selection.names().values())
    assert set(page.plot.data()["set"]) <= names
    assert isinstance(layout, pn.Column)
    assert page.plot.grid is not None


def test_the_density_plot_asks_for_a_sample_set_if_none_is_selected(ds):
    page = DensityStats(datastore=ds)
    ds.selection.choose_sets([])
    assert page.__panel__()[0] is page.sample_select_warning


def test_the_density_options_are_in_the_sidebar(ds):
    card = DensityStats(datastore=ds).sidebar()
    assert card.title == "Density plotting options"


def test_the_statistics_page_has_a_density_section_and_its_options(ds):
    page = StatsPage(datastore=ds)
    accordion = page.__panel__()[0]
    assert [column.name for column in accordion] == [
        "Oneway Statistics Plot",
        "Multiway Statistics Plot",
        "Density Plot",
    ]
    shown = [getattr(item, "object", None) for item in page.sidebar()]
    assert page.density.sidebar in shown


def show_in_browser(page):
    """Render the plot of a page, as a browser that shows the page does."""
    layout = page.__panel__()
    layout.get_root()
    return layout


def first_set(ds):
    return next(iter(ds.selection.sample_sets_of()))


@pytest.mark.parametrize("page_class", [OnewayStats, DensityStats])
def test_a_shown_page_follows_a_new_colour(ds, page_class):
    page = page_class(datastore=ds)
    show_in_browser(page)
    key = first_set(ds)
    name = ds.selection.names()[key]
    ds.selection.recolor_sample_set(key, "#123456")
    assert page.plot.colors[name] == "#123456"


@pytest.mark.parametrize(
    "page_class", [OnewayStats, MultiwayStats, DensityStats]
)
def test_a_shown_page_follows_a_new_name(ds, page_class):
    page = page_class(datastore=ds)
    show_in_browser(page)
    ds.selection.rename_sample_set(first_set(ds), "Renamed")
    assert "Renamed" in page.plot.names.values()


def test_a_shown_density_plot_is_drawn_again_with_the_new_colour(ds):
    page = DensityStats(datastore=ds)
    show_in_browser(page)
    key = first_set(ds)
    name = ds.selection.names()[key]
    ds.selection.recolor_sample_set(key, "#123456")
    assert page.plot.grid.colors[name] == "#123456"


@pytest.mark.parametrize(
    "page_class", [OnewayStats, MultiwayStats, DensityStats]
)
def test_a_page_that_is_not_shown_is_not_drawn_on_a_change(ds, page_class):
    page = page_class(datastore=ds)
    page.__panel__()  # made, but no browser shows it
    builds = []
    original = page.plot._build
    page.plot._build = lambda: builds.append(1) or original()
    ds.selection.recolor_sample_set(first_set(ds), "#123456")
    assert builds == []


@pytest.mark.parametrize("page_class", [OnewayStats, DensityStats])
def test_a_page_with_no_selected_set_gives_its_plot_no_sets(ds, page_class):
    page = page_class(datastore=ds)
    page.__panel__()  # no browser shows it, so it does not follow
    ds.selection.choose_sets([])
    assert page.__panel__()[0] is page.sample_select_warning
    assert page.plot.sample_sets == {}


@pytest.mark.parametrize("page_class", [OnewayStats, DensityStats])
def test_the_colours_come_from_the_selected_set_ids(
    ds, page_class, monkeypatch
):
    # Two sets with one name: the plot gets the colour of the selected one.
    table = ds.selection.sample_sets.copy()
    first, second = table.index[:2]
    table.loc[second, "name"] = table.loc[first, "name"]
    table.loc[first, "color"] = "#111111"
    table.loc[second, "color"] = "#222222"
    monkeypatch.setattr(ds.selection, "_sample_sets", lambda: table)
    monkeypatch.setattr(
        ds.selection,
        "sample_sets_of",
        lambda *a, **k: {first: [0, 1]},
    )
    page = page_class(datastore=ds)
    page.__panel__()
    assert page.plot.colors == {table.loc[first, "name"]: "#111111"}


def test_the_statistics_pages_leave_out_a_set_without_nodes(ds, monkeypatch):
    sample_sets = ds.selection.sample_sets_of()
    chosen = dict(list(sample_sets.items())[:2])
    monkeypatch.setattr(
        ds.selection,
        "sample_sets_of",
        lambda *a, **k: {**chosen, 99: []},
    )
    names = ds.selection.names()
    want = {names[key] for key in chosen}
    assert set(curve_names(OnewayStats(datastore=ds).__panel__())) == want
    page = MultiwayStats(datastore=ds)
    page.__panel__()
    assert len(page.plot.comparisons.options) == 1
    page.plot.comparisons.value = list(page.plot.comparisons.options.values())
    assert set(curve_names(page.__panel__())) == {
        "-".join(names[key] for key in chosen)
    }
