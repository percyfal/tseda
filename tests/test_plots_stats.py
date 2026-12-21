"""Tests for the statistics plots, which need no datastore."""

import holoviews as hv
import pandas as pd
import panel as pn
import pytest
from bokeh.models import Plot, Range1d
from holoviews.plotting.util import process_cmap

from tseda.compute import zscore
from tseda.plots import MultiwayStatsPlot, OnewayStatsPlot
from tseda.plots.stats import (
    COLORMAPS,
    MULTIWAY_FIG_TEXT,
    ONEWAY_FIG_TEXT,
    shared_y_range,
)

NAMES = {0: "CEU", 1: "CHB", 2: "YRI"}

GENES = pd.DataFrame(
    {"start": [10, 30, 60], "end": [50, 40, 90], "name": ["a", "b", "c"]}
)


@pytest.fixture
def sample_sets(ts):
    return {key: ts.samples(population=key).tolist() for key in NAMES}


@pytest.fixture
def plot(ts, sample_sets):
    return OnewayStatsPlot(
        ts=ts, sample_sets=sample_sets, names=NAMES, window_size=100_000
    )


def curves_of(plot):
    """Return the overlay of curves of a plot."""
    return plot.__panel__()[0][0].object


def curve_names(plot):
    return [layer.label for layer in curves_of(plot) if layer.label]


def stars_of(plot):
    return [layer for layer in curves_of(plot) if not layer.label]


def box_names(plot):
    boxes = plot.__panel__()[0][1].object
    return list(dict.fromkeys(boxes.data["series"]))


def texts_of(plot):
    return " ".join(
        pane.object
        for pane in plot.__panel__()
        if isinstance(pane, pn.pane.Markdown)
    )


def test_there_is_a_curve_and_a_box_for_every_sample_set(plot):
    assert curve_names(plot) == ["CEU", "CHB", "YRI"]
    assert box_names(plot) == ["CEU", "CHB", "YRI"]


def test_a_set_without_a_name_is_labelled_by_its_key(ts, sample_sets):
    plot = OnewayStatsPlot(
        ts=ts, sample_sets=sample_sets, names={0: "CEU"}, window_size=500_000
    )
    assert curve_names(plot) == ["CEU", "1", "2"]


def test_the_data_has_a_row_per_window_and_a_column_per_set(plot):
    data = plot.data()
    assert list(data.columns) == ["CEU", "CHB", "YRI"]
    assert data.shape == (10, 3)


def test_the_data_holds_the_statistic_of_each_set_in_each_window(small_ts):
    plot = OnewayStatsPlot(
        ts=small_ts,
        sample_sets={"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]},
        window_size=50,
    )
    # Sites at 10 ({0}) and 30 ({0, 1}) lie in the first window, sites at
    # 50 ({0..3}), 70 ({4, 5}) and 90 ({3}) in the second. Of the six
    # pairs of set a, 3 differ at a site with one derived sample and 4 at
    # one with two; diversity is the mean per pair, divided by the span.
    expected = pd.DataFrame(
        {
            "a": [(3 / 6 + 4 / 6) / 50, (3 / 6) / 50],
            "b": [0.0, (4 / 6) / 50],
        },
        index=[0.0, 50.0],
    )
    pd.testing.assert_frame_equal(plot.data(), expected, check_freq=False)
    plot.statistic = "Tajimas_D"
    sets = [[0, 1, 2, 3], [4, 5, 6, 7]]
    want = small_ts.Tajimas_D(sets, windows=[0, 50, 100], mode="site")
    assert plot.data().to_numpy() == pytest.approx(want, nan_ok=True)
    assert plot.data().to_numpy() != pytest.approx(
        expected.to_numpy(), nan_ok=True
    )


SAME_NAME_SETS = {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}


def test_a_name_label_and_a_key_label_may_not_clash(small_ts):
    # A set without a name is labelled by its key, which can equal the
    # name of another set.
    with pytest.raises(ValueError, match="same name '1'"):
        OnewayStatsPlot(
            ts=small_ts,
            sample_sets={1: [0, 1, 2, 3], "x": [4, 5, 6, 7]},
            names={"x": "1"},
            window_size=50,
        )


def test_sets_with_the_same_name_are_refused(small_ts):
    with pytest.raises(ValueError, match="same name 'x'"):
        OnewayStatsPlot(
            ts=small_ts,
            sample_sets=SAME_NAME_SETS,
            names={"a": "x", "b": "x"},
            window_size=50,
        )


def test_a_later_equal_name_is_refused_and_nothing_is_redrawn(small_ts):
    plot = OnewayStatsPlot(
        ts=small_ts, sample_sets=SAME_NAME_SETS, window_size=50
    )
    shown = list(plot.__panel__())
    with pytest.raises(ValueError, match="same name 'x'"):
        plot.names = {"a": "x", "b": "x"}
    assert list(plot.__panel__()) == shown


def test_equal_names_are_refused_when_nothing_would_be_drawn(small_ts):
    with pytest.raises(ValueError, match="same name 'x'"):
        OnewayStatsPlot(
            sample_sets=SAME_NAME_SETS, names={"a": "x", "b": "x"}
        )  # no tree sequence
    plot = OnewayStatsPlot(ts=small_ts, window_size=50)
    with pytest.raises(ValueError, match="same name 'x'"):
        plot.param.update(
            sample_sets=SAME_NAME_SETS, names={"a": "x", "b": "x"}
        )


def test_the_data_refuses_equal_names(small_ts):
    plot = OnewayStatsPlot(
        ts=small_ts,
        sample_sets=SAME_NAME_SETS,
        names={"a": "y", "b": "z"},
        window_size=50,
    )
    # Changing the dict in place does not redraw, but `data` still checks.
    plot.names["b"] = "y"
    with pytest.raises(ValueError, match="same name 'y'"):
        plot.data()


def test_different_names_that_look_alike_are_allowed(small_ts):
    plot = OnewayStatsPlot(
        ts=small_ts,
        sample_sets=SAME_NAME_SETS,
        names={"a": "x", "b": "x (2)"},
        window_size=50,
    )
    assert curve_names(plot) == ["x", "x (2)"]


def test_a_set_keeps_the_colour_of_its_name(small_ts):
    plot = OnewayStatsPlot(
        ts=small_ts,
        sample_sets={0: [0, 1], 1: [2, 3], 2: [4, 5]},
        names={0: "x", 1: "y", 2: "x (2)"},
        colors={"x": "red", "x (2)": "blue"},
        window_size=50,
    )
    want = {"x": "red", "x (2)": "blue"}
    assert curve_names(plot) == ["x", "y", "x (2)"]
    curve_colors = {}
    for layer in curves_of(plot):
        if layer.label and layer.label in want:
            style = hv.Store.lookup_options("bokeh", layer, "style")
            curve_colors[layer.label] = style.kwargs.get("color")
    assert curve_colors == want
    boxes = plot.__panel__()[0][1].object
    cmap = boxes.opts.get().kwargs["cmap"]
    assert {name: cmap[name] for name in want} == want  # "y" has a default


def test_the_data_needs_a_tree_sequence_and_a_sample_set(ts):
    with pytest.raises(ValueError, match="sample set"):
        OnewayStatsPlot().data()
    with pytest.raises(ValueError, match="sample set"):
        OnewayStatsPlot(ts=ts).data()


def test_without_input_the_plot_asks_for_a_sample_set():
    plot = OnewayStatsPlot()
    assert "sample set" in texts_of(plot)


def test_a_new_window_size_redraws_the_plot(plot):
    plot.window_size = 500_000
    assert plot.data().shape == (2, 3)
    assert len(curves_of(plot).get(0).dimension_values(0)) == 2


def test_a_new_statistic_redraws_the_plot(plot):
    assert "Diversity" in texts_of(plot)
    plot.statistic = "Tajimas_D"
    assert "Tajimas_D" in texts_of(plot)


def test_new_sample_sets_redraw_the_plot(plot, sample_sets):
    plot.sample_sets = {0: sample_sets[0]}
    assert curve_names(plot) == ["CEU"]
    assert box_names(plot) == ["CEU"]


def test_several_parameters_are_applied_with_one_redraw(plot, sample_sets):
    builds = []
    original = plot._build

    def counting():
        builds.append(1)
        return original()

    plot._build = counting
    plot.param.update(
        sample_sets={1: sample_sets[1]},
        names={1: "chb"},
        window_size=200_000,
    )
    assert len(builds) == 1
    assert curve_names(plot) == ["chb"]


def test_the_curves_and_the_boxes_share_the_y_range(plot):
    layout = plot.__panel__()
    shared = []
    for pane in (layout[0][0], layout[0][1]):
        figure = next(iter(pn.panel(pane).get_root().select({"type": Plot})))
        shared.append(figure.y_range)
    assert shared[0] is shared[1]


def test_there_are_no_stars_until_outliers_are_switched_on(plot):
    assert stars_of(plot) == []
    plot.mark_outliers = True
    assert stars_of(plot) != []
    plot.mark_outliers = False
    assert stars_of(plot) == []


def test_the_stars_follow_the_tail_the_user_chooses(plot):
    plot.param.update(mark_outliers=True, window_size=20_000)

    def count():
        return sum(len(layer) for layer in stars_of(plot))

    plot.outlier_tail = 1.0
    narrow = count()
    plot.outlier_tail = 10.0
    assert count() > narrow


def test_the_note_on_the_stars_says_they_are_not_a_significance_test(plot):
    plot.mark_outliers = True
    text = texts_of(plot)
    assert "not a test of significance" in text
    assert "2.5th" in text
    assert "97.5th" in text
    plot.mark_outliers = False
    assert "not a test of significance" not in texts_of(plot)


def test_uncalibrated_trees_have_only_site_mode(plot):
    assert plot.param.mode.objects == ["site"]


def test_calibrated_trees_also_have_branch_mode(small_ts):
    plot = OnewayStatsPlot(ts=small_ts, sample_sets={"a": [0, 1, 2, 3]})
    assert small_ts.time_units != "uncalibrated"
    assert plot.param.mode.objects == ["branch", "site"]


def test_the_mode_goes_back_to_site_when_the_trees_are_uncalibrated(
    small_ts, ts
):
    plot = OnewayStatsPlot(ts=small_ts, mode="branch")
    assert plot.mode == "branch"
    plot.ts = ts
    assert plot.mode == "site"
    assert plot.param.mode.objects == ["site"]


def test_the_trees_and_the_mode_can_be_changed_together(small_ts, ts):
    plot = OnewayStatsPlot(ts=ts, sample_sets={"a": [0, 1, 2, 3]})
    assert plot.param.mode.objects == ["site"]
    plot.param.update(ts=small_ts, mode="branch", window_size=50)
    assert plot.mode == "branch"
    assert plot.param.mode.objects == ["branch", "site"]
    assert curve_names(plot) == ["a"]


def test_branch_mode_is_refused_for_uncalibrated_trees(ts):
    with pytest.raises(ValueError, match="not available"):
        OnewayStatsPlot(ts=ts, mode="branch")


def test_a_mode_that_does_not_fit_new_trees_goes_back_to_site(small_ts, ts):
    plot = OnewayStatsPlot(ts=small_ts, sample_sets={"a": [0, 1, 2, 3]})
    plot.mode = "branch"
    plot.param.update(ts=ts, sample_sets={"a": ts.samples()[:4].tolist()})
    assert plot.mode == "site"
    assert curve_names(plot) == ["a"]


def test_the_plots_do_not_share_their_options(plot, ts):
    other = OnewayStatsPlot(ts=ts)
    plot.mark_outliers = True
    assert other.mark_outliers is False
    assert plot._layout is not other._layout


def test_the_controls_are_widgets_for_the_options(plot):
    controls, exclude = plot.controls
    assert exclude is plot.exclude
    assert isinstance(controls, pn.Param)
    for name in ["mode", "statistic", "window_size", "mark_outliers"]:
        assert controls.widget(name) is not None
    assert controls.widget("outlier_tail").name == "Outlier tail (%)"


def test_a_control_changes_the_plot(plot):
    controls = plot.controls[0]
    controls.widget("statistic").value = "Tajimas_D"
    assert plot.statistic == "Tajimas_D"
    controls.widget("mark_outliers").value = True
    assert stars_of(plot) != []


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


def ylabel_of(plot):
    return curves_of(plot).get(0).vdims[0].label


def test_the_data_are_the_statistic_until_z_transform_is_switched_on(plot):
    raw = plot.data()
    plot.z_transform = True
    z = plot.data()
    assert z.shape == raw.shape
    assert z.mean().to_numpy() == pytest.approx(0, abs=1e-9)
    assert z.std(ddof=0).to_numpy() == pytest.approx(1)
    plot.z_transform = False
    pd.testing.assert_frame_equal(plot.data(), raw)


def test_z_transform_redraws_with_its_label_and_note(plot):
    assert ylabel_of(plot) == "diversity"
    assert "Z scores" not in texts_of(plot)
    plot.z_transform = True
    assert ylabel_of(plot) == "diversity (Z score)"
    assert "Z scores" in texts_of(plot)
    plot.z_transform = False
    assert ylabel_of(plot) == "diversity"
    assert "Z scores" not in texts_of(plot)


def test_z_transform_alone_redraws_once(plot):
    builds = []
    original = plot._build
    plot._build = lambda: builds.append(1) or original()
    plot.z_transform = True
    assert len(builds) == 1


def test_the_curves_and_the_boxes_show_the_z_scores(plot):
    plot.z_transform = True
    expected = plot.data()
    curve = curves_of(plot).get(0)
    assert curve.dimension_values(1).tolist() == pytest.approx(
        expected.iloc[:, 0].tolist(), nan_ok=True
    )
    assert expected.iloc[:, 0].abs().max() < 10
    layout = plot.__panel__()
    figure = next(
        iter(pn.panel(layout[0][1]).get_root().select({"type": Plot}))
    )
    assert figure.y_range.start < 0 < figure.y_range.end
    assert figure.y_range.end < 10


def star_positions(plot):
    return [layer.dimension_values(0).tolist() for layer in stars_of(plot)]


def test_the_stars_mark_the_same_windows_with_z_scores(plot):
    plot.param.update(mark_outliers=True, window_size=20_000)
    raw = star_positions(plot)
    assert any(raw)
    plot.z_transform = True
    assert star_positions(plot) == raw


def test_the_stars_are_chosen_from_the_values_before_the_transform(plot):
    # With these values the 2.5% quantiles differ by rounding after the
    # transform: the raw values mark windows 0 and 41, the Z scores also 1.
    values = [0.5, 1.0] + [1 + 2**-52] * 39 + [1.5]
    raw = pd.DataFrame(
        {"CEU": values}, index=pd.Index(range(len(values)), dtype=float)
    )
    plot.param.update(mark_outliers=True, z_transform=True)
    plot._raw_data = lambda: raw
    plot.param.trigger("mark_outliers")
    assert star_positions(plot) == [[0.0, 41.0]]
    stars = stars_of(plot)[0]
    z = zscore(raw)["CEU"]
    assert stars.dimension_values(1).tolist() == pytest.approx(
        [z.iloc[0], z.iloc[41]]
    )


def test_z_transform_is_among_the_controls(plot):
    names = [w.name for w in plot.controls.select(pn.widgets.Checkbox)]
    assert "Z-transform" in names


# Multiway plot


@pytest.fixture
def multiway(ts, sample_sets):
    """Return a plot of the pair CEU & CHB (keys 0 and 1)."""
    plot = MultiwayStatsPlot(
        ts=ts, sample_sets=sample_sets, names=NAMES, window_size=100_000
    )
    plot.comparisons.value = [(0, 1)]
    return plot


def style_colors(plot):
    """Return the colour of each curve of a plot, by label."""
    colors = {}
    for layer in curves_of(plot):
        if layer.label:
            style = hv.Store.lookup_options("bokeh", layer, "style")
            colors[layer.label] = style.kwargs.get("color")
    return colors


def test_the_multiway_options_are_the_pairs_of_the_sample_sets(multiway):
    assert multiway.comparisons.options == {
        "CEU & CHB": (0, 1),
        "CEU & YRI": (0, 2),
        "CHB & YRI": (1, 2),
    }


def test_there_is_a_curve_and_a_box_for_every_chosen_pair(multiway):
    assert curve_names(multiway) == ["CEU-CHB"]
    multiway.comparisons.value = [(0, 1), (2, 1)]
    assert curve_names(multiway) == ["CEU-CHB", "YRI-CHB"]
    assert box_names(multiway) == ["CEU-CHB", "YRI-CHB"]


def test_the_multiway_plot_asks_for_what_it_needs(ts, sample_sets):
    assert "two sample sets" in texts_of(MultiwayStatsPlot())
    one = MultiwayStatsPlot(ts=ts, sample_sets={0: sample_sets[0]})
    assert "two sample sets" in texts_of(one)
    plot = MultiwayStatsPlot(ts=ts, sample_sets=sample_sets)
    assert "Select which sample sets to compare" in texts_of(plot)
    plot.comparisons.value = [(0, 1)]
    assert "Select which sample sets" not in texts_of(plot)


def test_the_multiway_data_holds_the_statistic_of_each_pair(small_ts):
    plot = MultiwayStatsPlot(
        ts=small_ts,
        sample_sets={"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]},
        window_size=50,
    )
    plot.comparisons.value = [("a", "b")]
    plot.statistic = "divergence"
    # Of the 16 pairs between the sets, 4 differ at the site at 10 and 8 at
    # the site at 30 (first window); 16, 8 and 4 pairs differ at the sites
    # at 50, 70 and 90 (second). Divergence is the mean per pair, divided by
    # the span of the window.
    expected = pd.DataFrame(
        {"a-b": [(4 + 8) / 16 / 50, (16 + 8 + 4) / 16 / 50]},
        index=[0.0, 50.0],
    )
    pd.testing.assert_frame_equal(plot.data(), expected, check_freq=False)
    plot.statistic = "Fst"
    sets = [[0, 1, 2, 3], [4, 5, 6, 7]]
    want = small_ts.Fst(sets, indexes=[(0, 1)], windows=[0, 50, 100])
    assert plot.data().to_numpy() == pytest.approx(want, nan_ok=True)


def test_the_multiway_data_needs_a_chosen_pair(ts, sample_sets):
    plot = MultiwayStatsPlot(ts=ts, sample_sets=sample_sets)
    with pytest.raises(ValueError, match="pair"):
        plot.data()
    with pytest.raises(ValueError, match="pair"):
        MultiwayStatsPlot().data()


def test_the_multiway_plot_refuses_equal_names(small_ts):
    with pytest.raises(ValueError, match="same name 'x'"):
        MultiwayStatsPlot(
            ts=small_ts,
            sample_sets={0: [0, 1], 1: [2, 3], 2: [4, 5]},
            names={0: "x", 1: "x", 2: "z"},
            window_size=50,
        )


def test_the_multiway_plot_refuses_equal_names_without_a_pair(small_ts):
    plot = MultiwayStatsPlot(ts=small_ts, window_size=50)
    with pytest.raises(ValueError, match="same name 'x'"):
        plot.param.update(
            sample_sets={0: [0, 1], 1: [2, 3]}, names={0: "x", 1: "x"}
        )
    plot = MultiwayStatsPlot(
        ts=small_ts, sample_sets={0: [0, 1], 1: [2, 3]}, window_size=50
    )
    with pytest.raises(ValueError, match="same name 'x'"):
        plot.names = {0: "x", 1: "x"}


def test_a_refused_name_leaves_the_pair_choice_as_it_was(small_ts):
    plot = MultiwayStatsPlot(
        ts=small_ts,
        sample_sets={0: [0, 1], 1: [2, 3]},
        names={0: "a", 1: "b"},
        window_size=50,
    )
    with pytest.raises(ValueError, match="same name"):
        plot.names = {0: "x", 1: "x"}
    assert list(plot.comparisons.options) == ["a & b"]


def test_pairs_whose_labels_would_be_equal_are_refused(small_ts):
    # The names `a-b` and `c`, and `a` and `b-c`, both give the label
    # `a-b-c`.
    plot = MultiwayStatsPlot(
        ts=small_ts,
        sample_sets={0: [0, 1], 1: [2, 3], 2: [4, 5], 3: [6, 7]},
        names={0: "a-b", 1: "c", 2: "a", 3: "b-c"},
        window_size=50,
    )
    with pytest.raises(ValueError, match="same label"):
        plot.comparisons.value = [(0, 1), (2, 3)]


def test_the_pairs_get_the_colours_of_the_colormap_in_order(multiway):
    multiway.comparisons.value = [(0, 1), (0, 2), (1, 2)]

    def expected(name):
        cmap = COLORMAPS[name]
        return process_cmap(cmap.name, provider=cmap.provider)[:3]

    labels = ["CEU-CHB", "CEU-YRI", "CHB-YRI"]
    assert list(style_colors(multiway).values()) == expected("glasbey_dark")
    multiway.colormap = "glasbey_light"
    assert list(style_colors(multiway)) == labels
    assert list(style_colors(multiway).values()) == expected("glasbey_light")
    assert expected("glasbey_light") != expected("glasbey_dark")


def test_a_pair_of_a_set_that_is_not_given_is_not_drawn(multiway, sample_sets):
    multiway.comparisons.value = [(0, 1), (0, 2)]
    assert curve_names(multiway) == ["CEU-CHB", "CEU-YRI"]
    multiway.sample_sets = {0: sample_sets[0], 1: sample_sets[1]}
    assert curve_names(multiway) == ["CEU-CHB"]
    assert multiway.comparisons.options == {"CEU & CHB": (0, 1)}
    # The pair stays chosen, so it comes back with its set.
    multiway.sample_sets = sample_sets
    assert curve_names(multiway) == ["CEU-CHB", "CEU-YRI"]


def test_the_options_follow_a_renamed_sample_set(multiway):
    multiway.names = {**NAMES, 0: "Renamed"}
    assert multiway.comparisons.options["Renamed & CHB"] == (0, 1)
    assert curve_names(multiway) == ["Renamed-CHB"]


def test_a_chosen_pair_is_drawn_when_the_names_contain_an_ampersand(multiway):
    multiway.names = {**NAMES, 0: "A & B"}
    assert curve_names(multiway) == ["A & B-CHB"]


def test_the_browser_gets_the_new_label_of_a_chosen_renamed_pair(multiway):
    model = multiway.comparisons.get_root()
    old_label = model.value[0]
    multiway.names = {**NAMES, 0: "Renamed"}
    assert model.value == ["Renamed & CHB"] != [old_label]
    assert multiway.comparisons.value == [(0, 1)]


def test_a_renamed_pair_is_drawn_once(multiway):
    builds = []
    original = multiway._build

    def counting():
        builds.append(1)
        return original()

    multiway._build = counting
    multiway.names = {**NAMES, 0: "Renamed"}
    assert len(builds) == 1


def test_several_multiway_parameters_are_applied_with_one_redraw(multiway):
    builds = []
    original = multiway._build

    def counting():
        builds.append(1)
        return original()

    multiway._build = counting
    multiway.param.update(
        statistic="divergence", window_size=200_000, colormap="glasbey_light"
    )
    assert len(builds) == 1


def test_the_multiway_plots_have_their_own_comparisons(multiway, ts):
    other = MultiwayStatsPlot(ts=ts, sample_sets=multiway.sample_sets)
    assert other.comparisons is not multiway.comparisons
    assert other.comparisons.value == []
    other.comparisons.value = [(1, 2)]
    assert multiway.comparisons.value == [(0, 1)]
    assert curve_names(multiway) == ["CEU-CHB"]


def test_a_new_multiway_statistic_redraws_the_plot(multiway):
    assert "Fst" in texts_of(multiway)
    multiway.statistic = "divergence"
    assert "divergence" in texts_of(multiway)


def windows_of(plot):
    """Return the window starts of the first curve drawn by a plot."""
    return curves_of(plot).get(0).dimension_values(0).tolist()


@pytest.mark.parametrize("make", [OnewayStatsPlot, MultiwayStatsPlot])
def test_a_new_window_size_alone_redraws_the_windows(make, small_ts):
    plot = make(
        ts=small_ts,
        sample_sets={"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]},
        window_size=100,
    )
    if make is MultiwayStatsPlot:
        plot.comparisons.value = [("a", "b")]
    assert windows_of(plot) == [0.0]
    plot.window_size = 50
    assert windows_of(plot) == [0.0, 50.0]


@pytest.mark.parametrize(
    ("make", "name", "value"),
    [
        (OnewayStatsPlot, "statistic", "Tajimas_D"),
        (OnewayStatsPlot, "window_size", 50),
        (OnewayStatsPlot, "mark_outliers", True),
        (OnewayStatsPlot, "outlier_tail", 5.0),
        (OnewayStatsPlot, "names", {"a": "A"}),
        (OnewayStatsPlot, "colors", {"a": "red"}),
        (OnewayStatsPlot, "sample_sets", {"a": [0, 1], "b": [2, 3]}),
        (OnewayStatsPlot, "annotations", GENES),
        (OnewayStatsPlot, "distribution", "both"),
        (OnewayStatsPlot, "excluded", ["a"]),
        (MultiwayStatsPlot, "distribution", "violin"),
        (OnewayStatsPlot, "x_range", Range1d(start=0, end=100)),
        (MultiwayStatsPlot, "x_range", Range1d(start=0, end=100)),
        (MultiwayStatsPlot, "annotations", GENES),
        (MultiwayStatsPlot, "statistic", "divergence"),
        (MultiwayStatsPlot, "window_size", 50),
        (MultiwayStatsPlot, "mark_outliers", True),
        (MultiwayStatsPlot, "outlier_tail", 5.0),
        (MultiwayStatsPlot, "colormap", "glasbey_light"),
        (MultiwayStatsPlot, "names", {"a": "A"}),
        (MultiwayStatsPlot, "sample_sets", {"a": [0, 1], "b": [2, 3]}),
    ],
)
def test_every_option_alone_redraws_the_plot_once(make, name, value, small_ts):
    plot = make(
        ts=small_ts,
        sample_sets={"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]},
        window_size=100,
    )
    builds = []
    original = plot._build

    def counting():
        builds.append(1)
        return original()

    plot._build = counting
    setattr(plot, name, value)
    assert len(builds) == 1


def test_a_chosen_pair_returns_with_its_set_in_a_shown_chooser(
    small_ts,
):
    sets = {"A": [0, 1], "B": [2, 3], "C": [4, 5]}
    plot = MultiwayStatsPlot(ts=small_ts, sample_sets=sets, window_size=50)
    plot.comparisons.value = [("A", "B"), ("A", "C")]
    plot.comparisons.get_root()  # Panel edits the value of a shown widget
    plot.sample_sets = {"A": [0, 1], "C": [4, 5]}
    assert curve_names(plot) == ["A-C"]
    assert plot.comparisons.value == [("A", "C")]
    plot.sample_sets = sets
    assert curve_names(plot) == ["A-B", "A-C"]
    assert plot.comparisons.value == [("A", "B"), ("A", "C")]


def test_a_choice_made_while_a_pair_is_unavailable_keeps_that_pair(small_ts):
    sets = {"A": [0, 1], "B": [2, 3], "C": [4, 5]}
    plot = MultiwayStatsPlot(ts=small_ts, sample_sets=sets, window_size=50)
    plot.comparisons.value = [("A", "B")]
    plot.comparisons.get_root()
    plot.sample_sets = {"A": [0, 1], "C": [4, 5]}
    plot.comparisons.value = [("A", "C")]
    assert curve_names(plot) == ["A-C"]
    plot.sample_sets = sets
    assert curve_names(plot) == ["A-B", "A-C"]
    assert plot.comparisons.value == [("A", "B"), ("A", "C")]


def test_a_pair_that_is_away_comes_back_in_its_place(small_ts):
    sets = {"A": [0, 1], "B": [2, 3], "C": [4, 5], "D": [6, 7]}
    plot = MultiwayStatsPlot(ts=small_ts, sample_sets=sets, window_size=50)
    plot.comparisons.value = [("A", "B")]
    plot.comparisons.get_root()
    plot.sample_sets = {"A": [0, 1], "C": [4, 5], "D": [6, 7]}
    plot.comparisons.value = [("A", "C"), ("C", "D")]
    assert curve_names(plot) == ["A-C", "C-D"]
    colors = style_colors(plot)
    plot.sample_sets = sets
    assert curve_names(plot) == ["A-B", "A-C", "C-D"]
    # Each pair gets the colour of its place, so A-B takes the first.
    assert list(style_colors(plot)) == ["A-B", "A-C", "C-D"]
    assert style_colors(plot)["A-B"] == next(iter(colors.values()))


def test_a_pair_that_is_away_keeps_its_place_when_an_earlier_one_goes(
    small_ts,
):
    sets = {"A": [0, 1], "B": [2, 3], "C": [4, 5], "D": [6, 7]}
    plot = MultiwayStatsPlot(ts=small_ts, sample_sets=sets, window_size=50)
    plot.comparisons.value = [("A", "C"), ("A", "B"), ("C", "D")]
    plot.comparisons.get_root()
    plot.sample_sets = {"A": [0, 1], "C": [4, 5], "D": [6, 7]}
    assert curve_names(plot) == ["A-C", "C-D"]
    plot.comparisons.value = [("C", "D")]
    plot.sample_sets = sets
    assert curve_names(plot) == ["A-B", "C-D"]
    plot.comparisons.value = [("A", "B"), ("C", "D"), ("A", "C")]
    assert curve_names(plot) == ["A-B", "C-D", "A-C"]


def test_a_pair_stays_chosen_when_its_sets_change_places(small_ts):
    sets = {"A": [0, 1], "B": [2, 3], "C": [4, 5]}
    plot = MultiwayStatsPlot(ts=small_ts, sample_sets=sets, window_size=50)
    plot.comparisons.value = [("A", "B")]
    plot.comparisons.get_root()
    plot.sample_sets = {
        "B": [2, 3],
        "A": [0, 1],
        "C": [4, 5],
        "D": [6, 7],
    }
    assert ("B", "A") in plot.comparisons.options.values()
    assert plot.comparisons.value == [("B", "A")]
    assert curve_names(plot) == ["A-B"]


def test_a_renamed_pair_gets_its_new_label_after_its_sets_changed_places(
    small_ts,
):
    sets = {"A": [0, 1], "B": [2, 3], "C": [4, 5]}
    plot = MultiwayStatsPlot(ts=small_ts, sample_sets=sets, window_size=50)
    plot.comparisons.value = [("A", "B")]
    model = plot.comparisons.get_root()
    plot.sample_sets = {
        "B": [2, 3],
        "A": [0, 1],
        "C": [4, 5],
        "D": [6, 7],
    }
    assert model.value == ["B & A"]
    plot.names = {"A": "Renamed"}
    assert model.value == ["B & Renamed"]
    assert curve_names(plot) == ["Renamed-B"]


def test_a_pair_set_in_code_keeps_its_order(small_ts):
    sets = {"A": [0, 1], "B": [2, 3]}
    plot = MultiwayStatsPlot(ts=small_ts, sample_sets=sets, window_size=50)
    plot.comparisons.value = [("B", "A")]
    assert curve_names(plot) == ["B-A"]
    plot.window_size = 100
    assert curve_names(plot) == ["B-A"]


def test_a_pair_keeps_its_order_when_another_pair_is_chosen(small_ts):
    sets = {"A": [0, 1], "B": [2, 3], "C": [4, 5]}
    plot = MultiwayStatsPlot(ts=small_ts, sample_sets=sets, window_size=50)
    plot.comparisons.value = [("B", "A")]
    plot.window_size = 100  # the widget now shows the pair as (A, B)
    assert plot.comparisons.value == [("A", "B")]
    plot.comparisons.value = [("A", "B"), ("A", "C")]
    assert curve_names(plot) == ["B-A", "A-C"]
    # A pair that was taken away and is chosen again is a new choice, and
    # takes the order of the widget.
    plot.comparisons.value = [("A", "C")]
    plot.comparisons.value = [("A", "B"), ("A", "C")]
    assert curve_names(plot) == ["A-B", "A-C"]


def test_the_same_sets_in_another_order_redraw_when_triggered(small_ts):
    sets = {"A": [0, 1], "B": [2, 3], "C": [4, 5]}
    plot = MultiwayStatsPlot(ts=small_ts, sample_sets=sets, window_size=50)
    plot.sample_sets = {"C": [4, 5], "B": [2, 3], "A": [0, 1]}
    assert list(plot.comparisons.options) == ["A & B", "A & C", "B & C"]
    plot.param.trigger("sample_sets")
    assert list(plot.comparisons.options) == ["C & B", "C & A", "B & A"]


def test_more_pairs_than_colours_use_the_colours_again(multiway):
    labels = [f"pair {i}" for i in range(300)]
    colors = multiway._pair_colors(labels)
    assert len(colors) == 300
    assert colors["pair 256"] == colors["pair 0"]
    cmap = COLORMAPS["glasbey_dark"]
    palette = process_cmap(cmap.name, provider=cmap.provider)
    assert len(set(colors.values())) == len(set(palette))


def test_the_multiway_plot_marks_outliers_when_asked(multiway):
    assert stars_of(multiway) == []
    multiway.param.update(mark_outliers=True, window_size=20_000)
    assert stars_of(multiway) != []
    assert "not a test of significance" in texts_of(multiway)


def test_the_multiway_plot_has_the_modes_that_fit_its_trees(small_ts, ts):
    plot = MultiwayStatsPlot(ts=small_ts, mode="branch")
    assert plot.param.mode.objects == ["branch", "site"]
    plot.param.update(ts=ts, window_size=100_000)
    assert plot.mode == "site"
    with pytest.raises(ValueError, match="not available"):
        MultiwayStatsPlot(ts=ts, mode="branch")


def test_the_multiway_controls_hold_the_options_and_the_choice_of_pairs(
    multiway,
):
    controls = multiway.controls
    assert multiway.comparisons in controls
    options, _, colormap = controls
    for name in ["mode", "statistic", "window_size", "mark_outliers"]:
        assert options.widget(name) is not None
    colormap.widget("colormap").value = "glasbey_light"
    assert multiway.colormap == "glasbey_light"
    options.widget("statistic").value = "divergence"
    assert "divergence" in texts_of(multiway)


def test_several_oneway_options_are_applied_with_one_redraw(plot):
    builds = []
    original = plot._build

    def counting():
        builds.append(1)
        return original()

    plot._build = counting
    plot.param.update(
        statistic="Tajimas_D", window_size=200_000, mark_outliers=True
    )
    assert len(builds) == 1


@pytest.mark.parametrize("statistic", ONEWAY_FIG_TEXT)
def test_the_oneway_caption_explains_the_statistic(plot, statistic):
    plot.statistic = statistic
    assert ONEWAY_FIG_TEXT[statistic] in texts_of(plot)
    assert "Lorem" not in texts_of(plot)


@pytest.mark.parametrize("statistic", MULTIWAY_FIG_TEXT)
def test_the_multiway_caption_explains_the_statistic(multiway, statistic):
    multiway.statistic = statistic
    assert MULTIWAY_FIG_TEXT[statistic] in texts_of(multiway)
    assert "Lorem" not in texts_of(multiway)


@pytest.mark.parametrize(
    "text", [*ONEWAY_FIG_TEXT.values(), *MULTIWAY_FIG_TEXT.values()]
)
def test_every_caption_tells_how_to_read_the_curves_and_the_panel(text):
    assert text.startswith("**")
    assert "x axis is the start of the window" in text
    assert "panel beside the curves" in text
    assert "boxes" in text
    assert "violins" in text


def test_the_multiway_plot_can_show_z_scores(multiway):
    raw = multiway.data()
    multiway.z_transform = True
    z = multiway.data()
    assert list(z.columns) == ["CEU-CHB"]
    assert z.mean().to_numpy() == pytest.approx(0, abs=1e-9)
    assert z.std(ddof=0).to_numpy() == pytest.approx(1)
    assert ylabel_of(multiway) == "Fst (Z score)"
    assert "Z scores" in texts_of(multiway)
    multiway.z_transform = False
    pd.testing.assert_frame_equal(multiway.data(), raw)
    assert ylabel_of(multiway) == "Fst"


def test_a_flat_curve_has_no_z_score_and_the_plot_still_draws(small_ts):
    plot = OnewayStatsPlot(
        ts=small_ts,
        sample_sets={"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]},
        window_size=100,
        z_transform=True,
    )
    assert plot.data().isna().all().all()
    assert "Z scores" in texts_of(plot)
