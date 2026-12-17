"""Tests for the statistics plots, which need no datastore."""

import holoviews as hv
import pandas as pd
import panel as pn
import pytest
from bokeh.models import Plot

from tseda.plots import OnewayStatsPlot
from tseda.plots.stats import shared_y_range

NAMES = {0: "CEU", 1: "CHB", 2: "YRI"}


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


def test_sets_with_the_same_label_each_get_a_curve(small_ts):
    plot = OnewayStatsPlot(
        ts=small_ts,
        sample_sets={1: [0, 1, 2, 3], "1": [4, 5, 6, 7]},
        window_size=50,
    )
    assert list(plot.data().columns) == ["1", "1 (2)"]
    assert curve_names(plot) == ["1", "1 (2)"]
    plot.names = {1: "same", "1": "same"}
    assert curve_names(plot) == ["same", "same (2)"]
    assert box_names(plot) == ["same", "same (2)"]


def test_a_set_with_a_suffixed_label_keeps_the_colour_of_its_name(small_ts):
    plot = OnewayStatsPlot(
        ts=small_ts,
        sample_sets={0: [0, 1], 1: [2, 3], 2: [4, 5]},
        names={0: "x", 1: "x", 2: "x (2)"},
        colors={"x": "red", "x (2)": "blue"},
        window_size=50,
    )
    labels = ["x", "x (2)", "x (2) (2)"]
    want = {"x": "red", "x (2)": "red", "x (2) (2)": "blue"}
    assert curve_names(plot) == labels
    curve_colors = {}
    for layer in curves_of(plot):
        if layer.label:
            style = hv.Store.lookup_options("bokeh", layer, "style")
            curve_colors[layer.label] = style.kwargs.get("color")
    assert curve_colors == want
    boxes = plot.__panel__()[0][1].object
    assert boxes.opts.get().kwargs["cmap"] == want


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
    controls = plot.controls
    assert isinstance(controls, pn.Param)
    for name in ["mode", "statistic", "window_size", "mark_outliers"]:
        assert controls.widget(name) is not None
    assert controls.widget("outlier_tail").name == "Outlier tail (%)"


def test_a_control_changes_the_plot(plot):
    controls = plot.controls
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
