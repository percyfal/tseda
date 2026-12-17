"""Windowed statistic curves widget."""

import holoviews as hv
import holoviews.plotting.bokeh  # registers the backend
import pandas as pd
import panel as pn
import param
from bokeh.models import Range
from panel.viewable import Viewer


def share_y_range(y_range: Range):
    """Return a HoloViews hook that gives a plot the shared `y_range`."""

    def hook(plot, element) -> None:
        plot.handles["plot"].y_range = y_range

    return hook


class WindowedCurves(Viewer):
    """Plot one curve per series of a windowed statistic.

    The widget only draws what it is given: it computes nothing and does
    not know about tree sequences or the datastore. Rows of `data` are
    windows and columns are series (e.g. sample sets), so the same widget
    serves one-way statistics (diversity per sample set) and multi-way
    statistics (Fst per pair of sample sets).

    Assign a new object to `data` or `colors` to update the plot; changing
    a DataFrame or dict in place does not trigger a redraw.

    Examples:
        >>> df = pd.DataFrame(
        ...     {"a": [1.0, 2.0], "b": [2.0, 1.0]}, index=[0, 5000]
        ... )
        >>> widget = WindowedCurves(data=df, colors={"a": "#1f77b4"})
        >>> len(widget.curves())
        2
    """

    data = param.DataFrame(
        default=None,
        doc=(
            "Statistic values. The index gives the x position of each "
            "window (numeric, e.g. window start) and each column is one "
            "curve, labelled by the column name."
        ),
    )
    colors = param.Dict(
        default={},
        doc=(
            "Mapping from column name to colour. Columns without an "
            "entry get the default colour cycle."
        ),
    )
    xlabel = param.String(default="Genome position (bp)", doc="x axis label")
    ylabel = param.String(default="Statistic", doc="y axis label")
    legend_position = param.Selector(
        default="right",
        objects=["right", "left", "top", "bottom", "inside"],
        doc="Where to place the legend.",
    )
    height = param.Integer(default=400, bounds=(50, None), doc="Plot height")
    y_range = param.ClassSelector(
        class_=Range,
        default=None,
        doc=(
            "Bokeh range of the y axis. Give the same range to several "
            "widgets to link their y axes: zooming or panning one does the "
            "same in the others. By default the plot has its own range, "
            "fitted to its data."
        ),
    )

    def __init__(self, **params):
        """Create the widget and draw the initial plot."""
        super().__init__(**params)
        self._pane = pn.pane.HoloViews(
            self.curves(), sizing_mode="stretch_width"
        )

    @param.depends(
        "data",
        "colors",
        "xlabel",
        "ylabel",
        "legend_position",
        "height",
        "y_range",
        watch=True,
    )
    def _update(self) -> None:
        self._pane.object = self.curves()

    def curves(self) -> hv.Overlay:
        """Build the overlay of curves from the current parameters.

        Returns:
            Overlay with one `hv.Curve` per column of `data`, or a single
            empty curve (axes only) if there is no data.
        """
        position = hv.Dimension("position", label=self.xlabel)
        statistic = hv.Dimension("statistic", label=self.ylabel)
        if self.data is None or self.data.shape[1] == 0:
            curves = [hv.Curve([], position, statistic)]
        else:
            curves = [
                self._make_curve(self.data, name, position, statistic)
                for name in self.data.columns
            ]
        overlay = hv.Overlay(curves).opts(
            legend_position=self.legend_position,
            height=self.height,
            responsive=True,
        )
        if self.y_range is not None:
            overlay = overlay.opts(hooks=[share_y_range(self.y_range)])
        return overlay

    def _make_curve(
        self,
        data: pd.DataFrame,
        name,
        position: hv.Dimension,
        statistic: hv.Dimension,
    ) -> hv.Curve:
        curve = hv.Curve(
            (data.index.to_numpy(), data[name].to_numpy()),
            position,
            statistic,
            label=str(name),
        )
        if name in self.colors:
            curve = curve.opts(color=self.colors[name])
        return curve

    def __panel__(self) -> pn.pane.HoloViews:
        """Return the pane that Panel displays for this widget."""
        return self._pane
