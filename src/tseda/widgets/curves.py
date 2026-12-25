"""Windowed statistic curves widget."""

import holoviews as hv
import holoviews.plotting.bokeh  # registers the backend
import pandas as pd
import panel as pn
import param
from bokeh.models import Range
from panel.viewable import Viewer

from ._helpers import holoviews_legend_options
from ._options import HasHeight, HasLegendPosition, HasTitle


def share_y_range(y_range: Range):
    """Return a HoloViews hook that gives a plot the shared `y_range`."""

    def hook(plot, element) -> None:
        plot.handles["plot"].y_range = y_range

    return hook


def set_borders(left, right):
    """Return a HoloViews hook that sets the minimum borders of a plot."""

    def hook(plot, element) -> None:
        figure = plot.handles["plot"]
        if left is not None:
            figure.min_border_left = left
        if right is not None:
            figure.min_border_right = right

    return hook


def share_x_range(x_range: Range):
    """Return a HoloViews hook that gives a plot the shared `x_range`."""

    def hook(plot, element) -> None:
        plot.handles["plot"].x_range = x_range

    return hook


class WindowedCurves(HasHeight, HasLegendPosition, HasTitle, Viewer):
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
    steps = param.Boolean(
        default=False,
        doc=(
            "Draw each curve as steps: the value of a row holds from its "
            "index to the index of the next row, as for a value per "
            "window or time bin. By default the points are joined by "
            "straight lines."
        ),
    )
    logx = param.Boolean(
        default=False,
        doc="Use a logarithmic x axis; rows with an index of 0 or less "
        "are not drawn.",
    )
    logy = param.Boolean(
        default=False,
        doc="Use a logarithmic y axis; values of 0 or less are not drawn.",
    )
    marked = param.DataFrame(
        default=None,
        doc=(
            "Windows to mark with a star on their curve: a boolean table "
            "with the index and columns of `data`, `True` for a marked "
            "window. By default nothing is marked."
        ),
    )
    xlabel = param.String(default="Genome position (bp)", doc="x axis label")
    ylabel = param.String(default="Statistic", doc="y axis label")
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

    x_range = param.ClassSelector(
        class_=Range,
        default=None,
        doc=(
            "Bokeh range of the x axis. Give the same range to other "
            "widgets, such as an `AnnotationTrack`, to link their x axes: "
            "zooming or panning one does the same in the others. By "
            "default the plot has its own range, fitted to its data."
        ),
    )

    border_left = param.Integer(
        default=None,
        bounds=(0, None),
        allow_None=True,
        doc=(
            "Minimum space in pixels left of the plot area. Give the same "
            "value as to a plot above or below, so that the axes line up."
        ),
    )
    border_right = param.Integer(
        default=None,
        bounds=(0, None),
        allow_None=True,
        doc="Minimum space in pixels right of the plot area.",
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
        "marked",
        "steps",
        "logx",
        "logy",
        "xlabel",
        "ylabel",
        "title",
        "legend_position",
        "height",
        "y_range",
        "x_range",
        "border_left",
        "border_right",
        watch=True,
    )
    def _update(self) -> None:
        self._pane.object = self.curves()

    def curves(self) -> hv.Overlay:
        """Build the overlay of curves from the current parameters.

        Returns:
            Overlay with one `hv.Curve` per column of `data`, or a single
            empty curve (axes only) if there is no data.

        Raises:
            ValueError: If `marked` does not have the shape of `data`.
        """
        self._check_marked()
        position = hv.Dimension("position", label=self.xlabel)
        statistic = hv.Dimension("statistic", label=self.ylabel)
        if self.data is None or self.data.shape[1] == 0:
            curves = [hv.Curve([], position, statistic)]
        else:
            curves = [
                self._make_curve(self.data, name, position, statistic)
                for name in self.data.columns
            ]
            curves += self._make_markers(position, statistic)
        overlay = hv.Overlay(curves).opts(
            title=self.title,
            **holoviews_legend_options(self.legend_position),
            height=self.height,
            logx=self.logx,
            logy=self.logy,
            responsive=True,
        )
        hooks = []
        if self.y_range is not None:
            hooks.append(share_y_range(self.y_range))
        if self.x_range is not None:
            hooks.append(share_x_range(self.x_range))
        if self.border_left is not None or self.border_right is not None:
            hooks.append(set_borders(self.border_left, self.border_right))
        if hooks:
            overlay = overlay.opts(hooks=hooks)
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
        if self.steps:
            curve = curve.opts(interpolation="steps-post")
        if name in self.colors:
            curve = curve.opts(color=self.colors[name])
        return curve

    def _check_marked(self) -> None:
        """Raise `ValueError` if `marked` does not have the shape of `data`.

        Checked before anything is drawn, so that a wrong table is refused
        also when there are no curves.
        """
        if self.marked is None or self.data is None:
            return
        if self.marked.shape != self.data.shape:
            raise ValueError(
                f"`marked` has shape {self.marked.shape} but `data` has "
                f"shape {self.data.shape}"
            )

    def _make_markers(
        self, position: hv.Dimension, statistic: hv.Dimension
    ) -> list[hv.Scatter]:
        """Return one set of stars per column that has marked windows.

        The stars have no label, so they do not appear in the legend.
        """
        if self.marked is None:
            return []
        markers = []
        for i, name in enumerate(self.data.columns):
            rows = self.marked.iloc[:, i].to_numpy(dtype=bool)
            if not rows.any():
                continue
            stars = hv.Scatter(
                (
                    self.data.index.to_numpy()[rows],
                    self.data[name].to_numpy()[rows],
                ),
                position,
                statistic,
            ).opts(marker="star", size=12, line_color="black")
            if name in self.colors:
                stars = stars.opts(color=self.colors[name])
            markers.append(stars)
        return markers

    def __panel__(self) -> pn.pane.HoloViews:
        """Return the pane that Panel displays for this widget."""
        return self._pane
