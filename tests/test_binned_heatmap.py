"""Tests for the heatmap with numeric axes."""

import holoviews as hv
import numpy as np
import pandas as pd
import pytest
from bokeh.models import ColorBar, Range1d

from tseda.widgets import BinnedHeatmap


@pytest.fixture
def table():
    return pd.DataFrame(
        [[1.0, np.nan], [10.0, 100.0]],
        index=[1.0, 10.0],
        columns=[0.0, 50.0],
    )


def cells(widget):
    """Read the rectangles that the figure draws."""
    figure = hv.render(widget.heatmap())
    data = figure.renderers[0].data_source.data
    return figure, {key: np.asarray(value) for key, value in data.items()}


def test_each_cell_spans_its_bin(table):
    _, data = cells(BinnedHeatmap(data=table, xend=100.0, yend=100.0))
    spans = sorted(
        zip(
            data["left"],
            data["right"],
            data["bottom"],
            data["top"],
            strict=True,
        )
    )
    assert spans == [
        (0.0, 50.0, 1.0, 10.0),
        (0.0, 50.0, 10.0, 100.0),
        (50.0, 100.0, 1.0, 10.0),
        (50.0, 100.0, 10.0, 100.0),
    ]


def test_values_sit_in_their_cells(table):
    _, data = cells(BinnedHeatmap(data=table, xend=100.0, yend=100.0))
    by_cell = {
        (left, bottom): value
        for left, bottom, value in zip(
            data["left"], data["bottom"], data["value"], strict=True
        )
    }
    assert by_cell[(0.0, 10.0)] == 10.0
    assert by_cell[(50.0, 10.0)] == 100.0
    assert np.isnan(by_cell[(50.0, 1.0)])


def test_the_last_bin_is_as_wide_as_the_one_before_by_default(table):
    _, data = cells(BinnedHeatmap(data=table))
    assert data["right"].max() == 100.0
    assert data["top"].max() == 19.0


def test_a_log_axis_repeats_the_ratio_of_the_last_bins(table):
    _, data = cells(BinnedHeatmap(data=table, logy=True))
    assert data["top"].max() == pytest.approx(100.0)


def test_logy_and_logz_reach_the_figure(table):
    widget = BinnedHeatmap(data=table, xend=100.0, yend=100.0)
    figure, _ = cells(widget)
    assert type(figure.y_scale).__name__ == "LinearScale"
    widget.logy = True
    figure, _ = cells(widget)
    assert type(figure.y_scale).__name__ == "LogScale"
    plot = hv.renderer("bokeh").get_plot(widget.heatmap())
    assert plot.handles["color_mapper"].__class__.__name__ == (
        "LinearColorMapper"
    )
    widget.logz = True
    plot = hv.renderer("bokeh").get_plot(widget.heatmap())
    assert plot.handles["color_mapper"].__class__.__name__ == (
        "LogColorMapper"
    )


def test_zero_is_blank_on_a_log_colour_scale():
    df = pd.DataFrame([[0.0, 5.0]], index=[1.0], columns=[0.0, 1.0])
    _, data = cells(BinnedHeatmap(data=df, xend=2.0, yend=2.0, logz=True))
    by_left = dict(zip(data["left"], data["value"], strict=True))
    assert np.isnan(by_left[0.0])
    assert by_left[1.0] == 5.0


def test_new_data_redraws(table):
    widget = BinnedHeatmap(data=table, xend=100.0, yend=100.0)
    before = widget.__panel__().object
    widget.data = table * 2
    assert widget.__panel__().object is not before
    _, data = cells(widget)
    assert data["value"][np.isfinite(data["value"])].max() == 200.0


def test_no_data_draws_empty_axes():
    figure = hv.render(BinnedHeatmap().heatmap())
    assert (
        len(figure.renderers) == 0
        or len(figure.renderers[0].data_source.data.get("left", [])) == 0
    )


@pytest.mark.parametrize(
    ("index", "columns", "message"),
    [
        ([10.0, 1.0], [0.0, 1.0], "increasing order"),
        ([1.0, 2.0], [1.0, 1.0], "increasing order"),
        (["a", "b"], [0.0, 1.0], "must be numbers"),
        ([0.0, 1.0], [0.0, 1.0], "positive"),
    ],
)
def test_bad_bins_are_refused(index, columns, message):
    df = pd.DataFrame(1.0, index=index, columns=columns)
    with pytest.raises(ValueError, match=message):
        BinnedHeatmap(data=df, logy=True, xend=5.0, yend=50.0)


def test_a_log_end_is_inferred_for_tiny_bins():
    df = pd.DataFrame(1.0, index=[1e-170, 1e-169], columns=[0.0, 1.0])
    _, data = cells(BinnedHeatmap(data=df, logy=True, xend=2.0))
    assert data["top"].max() == pytest.approx(1e-168, rel=1e-9, abs=0)


def test_a_log_end_is_inferred_when_the_ratio_is_huge():
    # 1e-10 / 1e-320 overflows, but the end, about 1e300, is representable.
    df = pd.DataFrame(1.0, index=[1e-320, 1e-10], columns=[0.0, 1.0])
    _, data = cells(BinnedHeatmap(data=df, logy=True, xend=2.0))
    assert data["top"].max() == pytest.approx(1e-10**2 / 1e-320, rel=1e-6)


def test_a_log_end_too_large_to_represent_is_refused():
    df = pd.DataFrame(1.0, index=[1e-10, 1e300], columns=[0.0, 1.0])
    with pytest.raises(ValueError, match="must be finite"):
        BinnedHeatmap(data=df, logy=True, xend=2.0)


def test_an_integer_end_too_large_for_a_float_is_refused():
    df = pd.DataFrame(1.0, index=[1.0, 2.0], columns=[0.0, 1.0])
    with pytest.raises(ValueError, match="must be a number"):
        BinnedHeatmap(data=df, xend=10**400, yend=3.0)


def test_a_large_integer_end_is_accepted_as_a_float():
    df = pd.DataFrame(1.0, index=[1.0, 2.0], columns=[0.0, 1.0])
    heatmap = BinnedHeatmap(data=df, xend=10**30, yend=3)
    assert heatmap.xend == 10**30


@pytest.mark.parametrize("axis", ["x", "y"])
def test_nan_bins_and_ends_are_refused(axis):
    df = pd.DataFrame(1.0, index=[1.0, 2.0], columns=[0.0, 1.0])
    ends = {"xend": 2.0, "yend": 3.0}
    ends[f"{axis}end"] = float("nan")
    with pytest.raises(ValueError, match="must be finite"):
        BinnedHeatmap(data=df, **ends)
    single = pd.DataFrame(
        1.0,
        index=[float("nan")] if axis == "y" else [1.0],
        columns=[float("nan")] if axis == "x" else [0.0],
    )
    with pytest.raises(ValueError, match="must be finite"):
        BinnedHeatmap(data=single, xend=2.0, yend=2.0)


def test_an_end_inside_the_last_bin_is_refused(table):
    with pytest.raises(ValueError, match="beyond the last bin"):
        BinnedHeatmap(data=table, xend=50.0)


def test_a_given_x_range_is_shared(table):
    shared = Range1d(start=0, end=100)
    widget = BinnedHeatmap(data=table, xend=100.0, yend=100.0, x_range=shared)
    assert hv.render(widget.heatmap()).x_range is shared


def test_the_x_range_is_its_own_by_default(table):
    first = BinnedHeatmap(data=table, xend=100.0, yend=100.0)
    second = BinnedHeatmap(data=table, xend=100.0, yend=100.0)
    assert first.x_range is None
    assert (
        hv.render(first.heatmap()).x_range
        is not hv.render(second.heatmap()).x_range
    )


def test_a_new_x_range_redraws(table):
    widget = BinnedHeatmap(data=table, xend=100.0, yend=100.0)
    shared = Range1d(start=0, end=100)
    widget.x_range = shared
    assert hv.render(widget.__panel__().object).x_range is shared


def test_the_borders_reach_the_figure(table):
    widget = BinnedHeatmap(
        data=table, xend=100.0, yend=100.0, border_left=100, border_right=20
    )
    figure = hv.render(widget.heatmap())
    assert (figure.min_border_left, figure.min_border_right) == (100, 20)


def test_the_colour_bar_is_at_the_right_by_default(table):
    widget = BinnedHeatmap(data=table, xend=100.0, yend=100.0)
    figure = hv.render(widget.heatmap())
    assert any(isinstance(m, ColorBar) for m in figure.right)
    assert not any(isinstance(m, ColorBar) for m in figure.above)


def test_the_colour_bar_can_be_placed_at_the_top(table):
    widget = BinnedHeatmap(
        data=table, xend=100.0, yend=100.0, colorbar_position="top"
    )
    figure = hv.render(widget.heatmap())
    assert any(isinstance(m, ColorBar) for m in figure.above)
    assert not any(isinstance(m, ColorBar) for m in figure.right)
