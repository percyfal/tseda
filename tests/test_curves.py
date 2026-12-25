"""Tests for the WindowedCurves widget."""

import holoviews as hv
import pandas as pd
import panel as pn
import pytest
from bokeh.models import DataRange1d, Legend

from tseda.widgets import WindowedCurves

hv.extension("bokeh")


@pytest.fixture
def df():
    return pd.DataFrame(
        {"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0]},
        index=[0.0, 100.0, 200.0],
    )


def labels(overlay):
    return [curve.label for curve in overlay]


def test_one_curve_per_column(df):
    widget = WindowedCurves(data=df)
    overlay = widget.curves()
    assert labels(overlay) == ["a", "b"]
    first = overlay.get(0)
    assert list(first.dimension_values(0)) == [0.0, 100.0, 200.0]
    assert list(first.dimension_values(1)) == [1.0, 2.0, 3.0]


def test_axis_labels(df):
    widget = WindowedCurves(data=df, xlabel="Position", ylabel="Diversity")
    curve = widget.curves().get(0)
    assert curve.kdims[0].label == "Position"
    assert curve.vdims[0].label == "Diversity"


def test_colors_applied_by_name(df):
    widget = WindowedCurves(data=df, colors={"b": "#ff0000"})
    overlay = widget.curves()
    style_a = hv.Store.lookup_options("bokeh", overlay.get(0), "style")
    style_b = hv.Store.lookup_options("bokeh", overlay.get(1), "style")
    assert style_b.kwargs["color"] == "#ff0000"
    assert style_a.kwargs.get("color") != "#ff0000"


def test_no_data_gives_empty_axes():
    widget = WindowedCurves()
    overlay = widget.curves()
    assert len(overlay) == 1
    assert len(overlay.get(0)) == 0


def test_update_on_new_data(df):
    widget = WindowedCurves(data=df)
    assert labels(widget._pane.object) == ["a", "b"]
    widget.data = df[["a"]]
    assert labels(widget._pane.object) == ["a"]
    widget.xlabel = "Other"
    assert widget._pane.object.get(0).kdims[0].label == "Other"


def test_renders_to_bokeh_model(df):
    widget = WindowedCurves(data=df)
    root = pn.panel(widget).get_root()
    assert root is not None


def stars(overlay):
    """Return the marker layers of an overlay (curves have labels)."""
    return [layer for layer in overlay if not layer.label]


def test_no_stars_by_default(df):
    assert stars(WindowedCurves(data=df).curves()) == []


def test_marked_windows_get_a_star_on_their_curve(df):
    marked = pd.DataFrame(
        {"a": [False, False, True], "b": [True, False, True]}, index=df.index
    )
    overlay = WindowedCurves(
        data=df, marked=marked, colors={"a": "#111111", "b": "#222222"}
    ).curves()
    first, second = stars(overlay)
    assert list(first.dimension_values(0)) == [200.0]
    assert list(first.dimension_values(1)) == [3.0]
    assert list(second.dimension_values(0)) == [0.0, 200.0]
    assert list(second.dimension_values(1)) == [3.0, 1.0]
    assert labels(overlay)[:2] == ["a", "b"]  # curves come first


def test_a_curve_without_marked_windows_gets_no_star(df):
    marked = pd.DataFrame(
        {"a": [False] * 3, "b": [False, True, False]}, index=df.index
    )
    layers = stars(WindowedCurves(data=df, marked=marked).curves())
    assert len(layers) == 1
    assert list(layers[0].dimension_values(1)) == [2.0]


def test_the_stars_are_not_in_the_legend(df):
    marked = pd.DataFrame({"a": [True] * 3, "b": [True] * 3}, index=df.index)
    widget = WindowedCurves(data=df, marked=marked)
    scatters = [
        layer for layer in widget.curves() if isinstance(layer, hv.Scatter)
    ]
    assert len(scatters) == 2
    root = pn.panel(widget).get_root()
    legend = next(iter(root.select({"type": Legend})))
    assert [item.label.value for item in legend.items] == ["a", "b"]


def test_new_marked_windows_redraw_the_plot(df):
    widget = WindowedCurves(data=df)
    assert stars(widget._pane.object) == []
    widget.marked = pd.DataFrame(
        {"a": [True, False, False], "b": [False] * 3}, index=df.index
    )
    assert len(stars(widget._pane.object)) == 1


def test_marked_windows_must_fit_the_data(df):
    widget = WindowedCurves(data=df)
    with pytest.raises(ValueError, match="shape"):
        WindowedCurves(data=df, marked=df.iloc[:2] > 0)
    assert widget.marked is None


def test_marked_windows_are_checked_also_when_there_are_no_curves():
    empty = pd.DataFrame(index=[0, 1])
    marked = pd.DataFrame({"a": [True, False]})
    with pytest.raises(ValueError, match="shape"):
        WindowedCurves(data=empty, marked=marked)
    # A matching (empty) table, or none, still gives an empty plot.
    assert len(WindowedCurves(data=empty, marked=empty > 0).curves()) == 1
    assert len(WindowedCurves(data=empty).curves()) == 1


def test_curves_given_one_x_range_share_it(df):
    shared = DataRange1d()
    first, second = (WindowedCurves(data=df, x_range=shared) for _ in range(2))
    assert hv.render(first.curves()).x_range is shared
    assert hv.render(second.curves()).x_range is shared


def test_curves_have_their_own_x_range_by_default(df):
    first, second = (WindowedCurves(data=df) for _ in range(2))
    assert (
        hv.render(first.curves()).x_range
        is not hv.render(second.curves()).x_range
    )


def test_changing_the_x_range_redraws_the_curves(df):
    widget = WindowedCurves(data=df)
    shared = DataRange1d()
    widget.x_range = shared
    assert hv.render(widget._pane.object).x_range is shared


def test_the_borders_of_the_curves_can_be_set(df):
    widget = WindowedCurves(data=df, border_left=90, border_right=30)
    figure = hv.render(widget.curves())
    assert figure.min_border_left == 90
    assert figure.min_border_right == 30


def first_line(widget):
    """Return the x and y values that the first curve is drawn through."""
    data = hv.render(widget.curves()).renderers[0].data_source.data
    return [list(values) for values in data.values()]


def test_the_curves_join_the_points_by_default(df):
    x, y = first_line(WindowedCurves(data=df))
    assert x == [0.0, 100.0, 200.0]
    assert y == [1.0, 2.0, 3.0]


def test_steps_draw_a_value_until_the_next_row(df):
    x, y = first_line(WindowedCurves(data=df, steps=True))
    assert x == [0.0, 100.0, 100.0, 200.0, 200.0]
    assert y == [1.0, 1.0, 2.0, 2.0, 3.0]


def test_the_axes_are_linear_by_default(df):
    figure = hv.render(WindowedCurves(data=df).curves())
    assert type(figure.x_scale).__name__ == "LinearScale"
    assert type(figure.y_scale).__name__ == "LinearScale"


def test_the_axes_can_be_logarithmic(df):
    figure = hv.render(
        WindowedCurves(data=df.iloc[1:], logx=True, logy=True).curves()
    )
    assert type(figure.x_scale).__name__ == "LogScale"
    assert type(figure.y_scale).__name__ == "LogScale"


def test_each_axis_is_logarithmic_on_its_own(df):
    figure = hv.render(WindowedCurves(data=df.iloc[1:], logx=True).curves())
    assert type(figure.x_scale).__name__ == "LogScale"
    assert type(figure.y_scale).__name__ == "LinearScale"


def test_changing_steps_and_log_axes_redraws_the_pane(df):
    widget = WindowedCurves(data=df.iloc[1:])
    before = widget._pane.object
    widget.param.update(steps=True, logx=True, logy=True)
    assert widget._pane.object is not before
    figure = hv.render(widget._pane.object)
    assert type(figure.x_scale).__name__ == "LogScale"
    assert len(figure.renderers[0].data_source.data["position"]) == 3
