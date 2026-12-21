"""Tests for leaving sample sets out of the one-way statistics plot."""

import holoviews as hv
import pandas as pd
import panel as pn
import pytest
from bokeh.models import CategoricalColorMapper

from tseda.plots import OnewayStatsPlot
from tseda.widgets.boxplot import DEFAULT_COLORS

SETS = {"a": [0, 1], "b": [2, 3], "c": [4, 5], "d": [6, 7]}


@pytest.fixture
def plot(small_ts):
    return OnewayStatsPlot(
        ts=small_ts,
        sample_sets=SETS,
        names={"a": "A", "b": "B", "c": "C", "d": "D"},
        window_size=50,
    )


def boxes_of(plot):
    """Return the labels of the boxes of a plot."""
    row = plot.__panel__()[0]
    long = row[1].object.data
    return list(dict.fromkeys(long["series"]))


def message_of(plot):
    first = plot.__panel__()[0]
    return first.object if isinstance(first, pn.pane.Markdown) else None


def count_builds(plot):
    builds = []
    original = plot._build

    def counting():
        builds.append(1)
        return original()

    plot._build = counting
    return builds


def test_every_set_is_shown_by_default(plot):
    assert plot.excluded == []
    assert list(plot.data().columns) == ["A", "B", "C", "D"]
    assert boxes_of(plot) == ["A", "B", "C", "D"]


def test_an_excluded_set_leaves_the_data_the_curves_and_the_boxes(plot):
    plot.excluded = ["b"]
    assert list(plot.data().columns) == ["A", "C", "D"]
    assert boxes_of(plot) == ["A", "C", "D"]
    curves = plot.__panel__()[0][0].object
    assert [c.label for c in curves] == ["A", "C", "D"]


def test_the_widget_offers_the_sets_by_name_with_their_keys(plot):
    assert dict(plot.exclude.options) == {
        "A": "a",
        "B": "b",
        "C": "c",
        "D": "d",
    }
    assert plot.exclude.value == []


def test_choosing_in_the_widget_excludes_and_redraws_once(plot):
    builds = count_builds(plot)
    plot.exclude.value = ["c", "a"]
    assert sorted(plot.excluded) == ["a", "c"]
    assert len(builds) == 1
    assert boxes_of(plot) == ["B", "D"]


def test_setting_excluded_in_code_updates_the_widget(plot):
    builds = count_builds(plot)
    plot.excluded = ["d"]
    assert plot.exclude.value == ["d"]
    assert len(builds) == 1


def test_clearing_the_widget_shows_every_set_again(plot):
    plot.excluded = ["a", "b"]
    plot.exclude.value = []
    assert plot.excluded == []
    assert boxes_of(plot) == ["A", "B", "C", "D"]


def test_an_excluded_set_that_goes_away_is_excluded_when_it_comes_back(plot):
    plot.excluded = ["b"]
    plot.sample_sets = {k: v for k, v in SETS.items() if k != "b"}
    assert plot.excluded == ["b"]
    assert plot.exclude.value == []
    assert boxes_of(plot) == ["A", "C", "D"]
    plot.sample_sets = SETS
    assert plot.exclude.value == ["b"]
    assert boxes_of(plot) == ["A", "C", "D"]


def test_editing_the_widget_keeps_the_exclusion_of_a_set_that_is_away(plot):
    plot.excluded = ["b", "c"]
    plot.sample_sets = {k: v for k, v in SETS.items() if k != "b"}
    plot.exclude.value = []
    assert plot.excluded == ["b"]


def test_a_new_set_is_shown(plot):
    plot.excluded = ["a"]
    plot.sample_sets = {**SETS, "e": [0, 4]}
    assert "e" not in plot.excluded
    assert boxes_of(plot) == ["B", "C", "D", "e"]


def test_renaming_an_excluded_set_keeps_it_excluded(plot):
    plot.excluded = ["b"]
    plot.names = {"a": "A", "b": "Bee", "c": "C", "d": "D"}
    assert plot.exclude.value == ["b"]
    assert "Bee" in plot.exclude.options
    assert boxes_of(plot) == ["A", "C", "D"]


def test_with_every_set_excluded_the_plot_says_so(plot):
    plot.excluded = list(SETS)
    assert "excluded" in message_of(plot)
    with pytest.raises(ValueError, match="excluded"):
        plot.data()


def test_every_set_has_a_default_colour_of_its_place(plot):
    assert plot._label_colors() == {
        "A": DEFAULT_COLORS[0],
        "B": DEFAULT_COLORS[1],
        "C": DEFAULT_COLORS[2],
        "D": DEFAULT_COLORS[3],
    }


def test_the_other_sets_keep_their_colours_when_one_is_excluded(plot):
    before = plot._label_colors()
    plot.excluded = ["a"]
    assert plot._label_colors() == {
        name: color for name, color in before.items() if name != "A"
    }


def test_an_excluded_key_that_is_away_does_not_change_the_colours(plot):
    before = plot._label_colors()
    plot.excluded = ["not_a_set"]
    assert plot._label_colors() == before


def curve_colors(plot):
    """Return the line colour of each curve drawn, in order."""
    figure = hv.render(plot.__panel__()[0][0].object)
    return [
        r.glyph.line_color
        for r in figure.renderers
        if type(r.glyph).__name__ == "Line"
    ]


def box_colors(plot):
    figure = hv.render(plot.__panel__()[0][1].object)
    (mapper,) = list(figure.select({"type": CategoricalColorMapper}))
    return dict(zip(mapper.factors, mapper.palette, strict=True))


def test_curves_and_boxes_agree_and_keep_their_colours_when_excluding(plot):
    before = box_colors(plot)
    assert curve_colors(plot) == list(before.values())
    plot.excluded = ["b"]
    after = box_colors(plot)
    assert after == {k: v for k, v in before.items() if k != "B"}
    assert curve_colors(plot) == list(after.values())


def test_a_set_without_finite_values_does_not_shift_the_other_colours(
    small_ts,
):
    # A set of one sample has no diversity, so it has no box.
    sets = {"a": [0], "b": [2, 3], "c": [4, 5]}
    plot = OnewayStatsPlot(ts=small_ts, sample_sets=sets, window_size=50)
    before = box_colors(plot)
    plot.excluded = ["c"]
    assert box_colors(plot)["b"] == before["b"] == DEFAULT_COLORS[1]


def test_given_colours_are_used_for_the_shown_sets(plot):
    plot.colors = {"A": "red", "C": "blue"}
    plot.excluded = ["c"]
    assert plot._label_colors() == {
        "A": "red",
        "B": DEFAULT_COLORS[1],
        "D": DEFAULT_COLORS[3],
    }


def test_the_names_of_excluded_sets_are_still_checked(small_ts):
    with pytest.raises(ValueError, match="same name"):
        OnewayStatsPlot(
            ts=small_ts,
            sample_sets=SETS,
            names={"a": "X", "b": "X"},
            excluded=["a"],
            window_size=50,
        )


def test_the_choice_can_be_given_when_the_plot_is_made(small_ts):
    plot = OnewayStatsPlot(
        ts=small_ts, sample_sets=SETS, excluded=["a", "d"], window_size=50
    )
    assert plot.exclude.value == ["a", "d"]
    assert boxes_of(plot) == ["b", "c"]


def test_the_widget_is_in_the_controls(plot):
    _options, exclude = plot.controls
    assert exclude is plot.exclude
    assert exclude.name == "Exclude sample sets"


def test_excluding_a_set_changes_the_statistic_of_the_others_not(plot):
    full = plot.data()
    plot.excluded = ["a"]
    pd.testing.assert_frame_equal(plot.data(), full[["B", "C", "D"]])


def test_the_curves_are_rendered_without_the_excluded_set(plot):
    plot.excluded = ["a", "b"]
    figure = hv.render(plot.__panel__()[0][0].object)
    assert figure is not None


def test_a_change_of_the_sets_does_not_reorder_or_redraw_twice(plot):
    plot.excluded = ["b", "c"]
    builds = count_builds(plot)
    plot.sample_sets = {k: v for k, v in SETS.items() if k != "b"}
    assert plot.excluded == ["b", "c"]
    assert len(builds) == 1


def test_a_rename_tells_the_browser_the_new_labels_of_chosen_sets(plot):
    plot.excluded = ["b"]
    events = []
    plot.exclude.param.watch(events.append, "value")
    plot.names = {"a": "A", "b": "Bee", "c": "C", "d": "D"}
    assert len(events) == 1
