"""Tests for the statistics pages."""

import pandas as pd
import panel as pn
import pytest
from bokeh.models import Plot

from tseda.vpages.stats import MultiwayStats, OnewayStats, shared_y_range


def curve_names(layout):
    """Return the names of the curves in a shown plot."""
    return [curve.label for curve in layout[0][0].object]


def box_names(layout):
    """Return the names of the boxes beside the curves of a shown plot."""
    boxes = layout[0][1].object
    return list(dict.fromkeys(boxes.data["series"]))


@pytest.fixture
def multiway():
    """Return a function that shows the multiway plot of a store."""

    def show(ds, comparisons=None):
        page = MultiwayStats(datastore=ds)
        page.set_multichoice_options()
        chosen = comparisons or list(page.comparisons.options.values())[:1]
        page.comparisons.value = chosen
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
    page.set_multichoice_options()
    count = len(ds.selection.sample_sets_of())
    assert len(page.comparisons.options) == count * (count - 1) // 2
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.choose_sets([first])
    page.set_multichoice_options()
    assert page.comparisons.options == {}


def test_the_oneway_plot_shows_the_new_name_when_shown_again(ds):
    first = next(iter(ds.selection.sample_sets_of()))
    ds.selection.rename_sample_set(first, "Renamed")
    layout = OnewayStats(datastore=ds).__panel__()
    assert "Renamed" in curve_names(layout)


def shown(page):
    """Return the pane of a page, as the browser binds it."""
    return pn.panel(page.__panel__)


def options_of(page):
    """Return the choices offered by the comparisons of a page.

    A choice is the pair of sample set ids; the page shows the names.
    """
    options = dict(page.comparisons.param.values()["options"])
    return list(options.values())


def test_the_comparisons_of_a_page_are_its_own(ds):
    first = MultiwayStats(datastore=ds)
    second = MultiwayStats(datastore=ds)
    first.set_multichoice_options()
    assert first.comparisons is not second.comparisons
    assert options_of(first)
    assert options_of(second) == []
    assert list(MultiwayStats.comparisons.param.values()["options"]) == []


def label_of(ds, comparison):
    """Return the curve label of a comparison, a pair of sample set ids."""
    first, second = comparison
    names = ds.selection.names()
    return f"{names[first]}-{names[second]}"


def drawn(pane):
    """Return the curve labels of a shown page, or its message.

    `ParamMethod` keeps what it has drawn in `_pane`; it has no public
    accessor for it.
    """
    inner = pane._pane
    if isinstance(inner, pn.Column):
        return curve_names(inner)
    return inner.object


def test_a_choice_redraws_only_the_page_it_was_made_on(ds):
    first = MultiwayStats(datastore=ds)
    second = MultiwayStats(datastore=ds)
    for page in (first, second):
        page.set_multichoice_options()
    first_pane, second_pane = shown(first), shown(second)
    second_before = drawn(second_pane)
    first_choice, second_choice = options_of(first)[:2]

    first.comparisons.value = [first_choice]
    assert second.comparisons.value == []
    assert drawn(first_pane) == [label_of(ds, first_choice)]
    assert drawn(second_pane) == second_before

    second.comparisons.value = [second_choice]
    assert first.comparisons.value == [first_choice]
    assert drawn(second_pane) == [label_of(ds, second_choice)]
    assert drawn(first_pane) == [label_of(ds, first_choice)]


def test_the_options_show_the_names_of_the_sample_sets(ds):
    page = MultiwayStats(datastore=ds)
    page.set_multichoice_options()
    names = ds.selection.names()
    for label, (first, second) in page.comparisons.options.items():
        assert label == f"{names[first]} & {names[second]}"


def test_the_options_follow_a_renamed_sample_set(ds):
    first, second = list(ds.selection.sample_sets_of())[:2]
    ds.selection.rename_sample_set(first, "Renamed")
    page = MultiwayStats(datastore=ds)
    page.set_multichoice_options()
    other = ds.selection.names()[second]
    assert page.comparisons.options[f"Renamed & {other}"] == (first, second)


def test_a_chosen_pair_is_drawn_when_the_names_contain_an_ampersand(ds):
    first, second = list(ds.selection.sample_sets_of())[:2]
    ds.selection.rename_sample_set(first, "A & B")
    page = MultiwayStats(datastore=ds)
    page.set_multichoice_options()
    other = ds.selection.names()[second]
    page.comparisons.value = [(first, second)]
    layout = page.__panel__()
    assert curve_names(layout) == [f"A & B-{other}"]


def test_the_browser_gets_the_new_label_of_a_chosen_renamed_pair(ds):
    first, second = list(ds.selection.sample_sets_of())[:2]
    page = MultiwayStats(datastore=ds)
    page.set_multichoice_options()
    page.comparisons.value = [(first, second)]
    model = page.comparisons.get_root()
    old_label = model.value[0]
    ds.selection.rename_sample_set(first, "Renamed")
    page.set_multichoice_options()
    other = ds.selection.names()[second]
    assert model.value == [f"Renamed & {other}"] != [old_label]
    assert page.comparisons.value == [(first, second)]


def test_the_oneway_plot_has_a_box_for_every_curve(ds):
    layout = OnewayStats(datastore=ds).__panel__()
    assert box_names(layout) == curve_names(layout)


def test_the_multiway_plot_has_a_box_for_every_curve(ds, multiway):
    layout = multiway(ds)
    assert box_names(layout) == curve_names(layout)


def test_the_curves_and_the_boxes_share_the_y_range(ds):
    layout = OnewayStats(datastore=ds).__panel__()
    curves, boxes = layout[0][0], layout[0][1]
    shared = []
    for pane in (curves, boxes):
        plot = next(iter(pn.panel(pane).get_root().select({"type": Plot})))
        shared.append(plot.y_range)
    assert shared[0] is shared[1]


def test_the_shared_y_range_fits_the_values_with_some_room():
    data = pd.DataFrame({"a": [1.0, float("nan"), 3.0], "b": [2.0, 2.0, 2.0]})
    y_range = shared_y_range(data)
    assert y_range.start < 1.0 < 3.0 < y_range.end
    assert y_range.start == pytest.approx(0.9)
    assert y_range.end == pytest.approx(3.1)


@pytest.mark.parametrize("value", [0.0, 5.0, float("nan")])
def test_the_shared_y_range_of_flat_or_empty_data_has_a_span(value):
    y_range = shared_y_range(pd.DataFrame({"a": [value, value]}))
    assert y_range.end > y_range.start


def stars_in(layout):
    """Return the star layers of the curves of a shown plot."""
    return [layer for layer in layout[0][0].object if not layer.label]


def test_there_are_no_stars_until_outliers_are_switched_on(ds):
    page = OnewayStats(datastore=ds)
    assert stars_in(page.__panel__()) == []
    page.mark_outliers = True
    assert stars_in(page.__panel__()) != []


def test_the_stars_follow_the_tail_the_user_chooses(ds):
    page = OnewayStats(datastore=ds, mark_outliers=True)

    def count():
        return sum(len(layer) for layer in stars_in(page.__panel__()))

    page.outlier_tail = 1.0
    narrow = count()
    page.outlier_tail = 10.0
    assert count() > narrow


def test_the_note_on_the_stars_says_they_are_not_a_significance_test(ds):
    page = OnewayStats(datastore=ds, mark_outliers=True)
    layout = page.__panel__()
    text = " ".join(
        pane.object for pane in layout if isinstance(pane, pn.pane.Markdown)
    )
    assert "not a test of significance" in text
    assert "2.5th" in text
    assert "97.5th" in text
    page.mark_outliers = False
    layout = page.__panel__()
    assert "not a test of significance" not in " ".join(
        pane.object for pane in layout if isinstance(pane, pn.pane.Markdown)
    )


def test_the_multiway_plot_marks_outliers_too(ds):
    page = MultiwayStats(datastore=ds, mark_outliers=True)
    page.set_multichoice_options()
    page.comparisons.value = list(page.comparisons.options.values())[:1]
    assert stars_in(page.__panel__()) != []


def test_the_pages_have_their_own_outlier_options(ds):
    first, second = OnewayStats(datastore=ds), OnewayStats(datastore=ds)
    first.mark_outliers = True
    assert second.mark_outliers is False
