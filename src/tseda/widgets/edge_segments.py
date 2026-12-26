"""Edges drawn as horizontal segments, with an optional histogram."""

import holoviews as hv
import holoviews.plotting.bokeh  # registers the backend
import numpy as np
import pandas as pd
import panel as pn
import param
from bokeh.models import Range1d
from panel.viewable import Viewer

from ._options import HasBorders, HasHeight, HasTitle, HasXRange
from .curves import set_borders, share_x_range, share_y_range

HISTOGRAM_WIDTH = 150
EDGE_COLUMNS = ["left", "right", "time"]
HISTOGRAM_COLUMNS = ["start", "end", "span"]


class EdgeSegments(HasHeight, HasTitle, HasXRange, HasBorders, Viewer):
    """Draw edges as horizontal segments over position and time.

    Each edge is a segment from its left to its right coordinate at one
    height, the time of its parent or its child. A histogram of the edge
    times can stand beside the segments and shares their time axis. The
    widget only draws what it is given and computes nothing.

    Every segment is sent to the browser, which is slow for more than
    about a hundred thousand edges; `BinnedHeatmap` draws a count of the
    edges in a grid instead.

    Assign a new object to `data` or `histogram` to update the plot;
    changing a DataFrame in place does not trigger a redraw.

    Examples:
        >>> import pandas as pd
        >>> edges = pd.DataFrame(
        ...     {
        ...         "left": [0.0, 50.0],
        ...         "right": [50.0, 100.0],
        ...         "time": [1.0, 10.0],
        ...     }
        ... )
        >>> widget = EdgeSegments(data=edges, logy=True)
        >>> widget.segments().kdims[0].name
        'left'
    """

    data = param.DataFrame(
        default=None,
        doc=(
            "The edges, one row each, with the columns `left`, `right` "
            "and `time`. Without edges only the axes are drawn."
        ),
    )
    histogram = param.DataFrame(
        default=None,
        doc=(
            "A histogram of the times to draw beside the segments: one "
            "row per time bin, with the columns `start`, `end` and "
            "`span` (the height of the bar); each bin starts where the "
            "one before ends. Without it no histogram is drawn."
        ),
    )
    logy = param.Boolean(
        default=True,
        doc=(
            "Draw the time axis on a log scale. The times, and the bins "
            "of the histogram, must then be positive."
        ),
    )
    line_width = param.Number(
        default=1.0,
        bounds=(0.1, 20),
        doc="Width in pixels of the segments.",
    )
    xlabel = param.String(default="Position", doc="x axis label")
    ylabel = param.String(default="Time", doc="y axis label")
    height = param.Integer(default=350)

    def __init__(self, **params):
        """Create the widget and draw the initial plot."""
        super().__init__(**params)
        self._row = pn.Row(
            *self._panes(), sizing_mode="stretch_width", margin=0
        )

    @param.depends(
        "data",
        "histogram",
        "logy",
        "line_width",
        "title",
        "xlabel",
        "ylabel",
        "height",
        "x_range",
        "border_left",
        "border_right",
        watch=True,
    )
    def _update(self) -> None:
        self._row[:] = self._panes()

    def _limits(self) -> tuple[float, float]:
        """Return the limits of the time axis, with a margin.

        A log axis starts at 0.01 unless it is told where to start, which
        would leave most of a plot of edges from time 1 empty.
        """
        if self.data is not None and not self.data.empty:
            _check_columns(self.data, EDGE_COLUMNS, "data")
        if self.histogram is not None and not self.histogram.empty:
            _check_columns(self.histogram, HISTOGRAM_COLUMNS, "histogram")
        times = []
        if self.data is not None and not self.data.empty:
            times += [self.data["time"].min(), self.data["time"].max()]
        if self.histogram is not None and not self.histogram.empty:
            times += [self.histogram["start"].min()]
            times += [self.histogram["end"].max()]
        if not times:
            return (1.0, 10.0) if self.logy else (0.0, 1.0)
        low, high = float(min(times)), float(max(times))
        if self.logy:
            return low / 1.2, high * 1.2
        margin = 0.05 * (high - low) or 1.0
        return low - margin, high + margin

    def segments(self) -> hv.Segments:
        """Build the segments from the current parameters.

        Returns:
            `hv.Segments` with one segment per edge, or an empty one
            (axes only) if there are no edges.

        Raises:
            ValueError: If `data` lacks one of the columns `left`, `right`
                and `time`, or the times are not positive on a log axis.
        """
        kdims = ["left", "time", "right", "time"]
        if self.data is None or self.data.empty:
            frame = pd.DataFrame({name: [] for name in EDGE_COLUMNS})
        else:
            _check_columns(self.data, EDGE_COLUMNS, "data")
            frame = self.data[EDGE_COLUMNS]
            if self.logy and not (frame["time"] > 0).all():
                raise ValueError(
                    "The times of the edges must be positive on a log axis"
                )
        return hv.Segments(frame, kdims=kdims).opts(
            logy=self.logy,
            ylim=self._limits(),
            line_width=self.line_width,
            tools=["hover"],
            title=self.title,
            xlabel=self.xlabel,
            ylabel=self.ylabel,
            height=self.height,
            responsive=True,
            hooks=self._x_hooks(),
        )

    def _x_hooks(self) -> list:
        """Return the hooks for the shared x range and the borders."""
        hooks = []
        if self.x_range is not None:
            hooks.append(share_x_range(self.x_range))
        if self.border_left is not None or self.border_right is not None:
            hooks.append(set_borders(self.border_left, self.border_right))
        return hooks

    def bars(self) -> hv.Histogram | None:
        """Build the histogram of the times, lying on its side.

        Returns:
            `hv.Histogram` whose bars run from left to right, or None
            if no `histogram` is given.

        Raises:
            ValueError: If `histogram` lacks one of the columns `start`,
                `end` and `span`, its bins have gaps between them, or its
                bins are not positive on a log axis.
        """
        if self.histogram is None:
            return None
        edges = np.array([])
        heights = np.array([])
        if not self.histogram.empty:
            _check_columns(self.histogram, HISTOGRAM_COLUMNS, "histogram")
            starts = self.histogram["start"].to_numpy(dtype=float)
            ends = self.histogram["end"].to_numpy(dtype=float)
            if not np.allclose(starts[1:], ends[:-1], rtol=1e-9, atol=0):
                raise ValueError(
                    "Each bin of the histogram must start where the "
                    "one before ends"
                )
            edges = np.append(starts, ends[-1])
            heights = self.histogram["span"].to_numpy(dtype=float)
            if self.logy and not edges[0] > 0:
                raise ValueError(
                    "The bins of the histogram must be positive on a log axis"
                )
        element = hv.Histogram((heights, edges), kdims="time", vdims="span")
        return element.opts(
            invert_axes=True,
            logy=self.logy,
            # Before the axes are swapped, the time is x and the span y.
            xlim=self._limits(),
            width=HISTOGRAM_WIDTH,
            height=self.height,
            xaxis=None,
            yaxis=None,
            toolbar=None,
            tools=["hover"],
        )

    def _panes(self) -> list[pn.pane.HoloViews]:
        """Make the pane of the segments, and of the histogram if given.

        The two plots share the range of the time axis, so that zooming
        one zooms the other.
        """
        segments = self.segments()
        bars = self.bars()
        if bars is None:
            return [pn.pane.HoloViews(segments, sizing_mode="stretch_width")]
        shared = Range1d(*self._limits())
        segments = segments.opts(
            hooks=[*self._x_hooks(), share_y_range(shared)]
        )
        bars = bars.opts(hooks=[share_y_range(shared)])
        return [
            pn.pane.HoloViews(segments, sizing_mode="stretch_width"),
            pn.pane.HoloViews(bars, width=HISTOGRAM_WIDTH + 30),
        ]

    def __panel__(self) -> pn.Row:
        """Return the row that Panel displays for this widget."""
        return self._row


def _check_columns(frame: pd.DataFrame, names: list[str], what: str) -> None:
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise ValueError(
            f"`{what}` needs the columns {names}; missing {missing}"
        )
