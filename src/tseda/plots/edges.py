"""Edges of a tree sequence over the genome and time."""

import numpy as np
import panel as pn
import param
import tskit

from tseda.compute import (
    edge_coverage,
    edge_table,
    edge_time_breaks,
    edge_time_histogram,
)
from tseda.widgets import (
    BinnedHeatmap,
    EdgeSegments,
    HasBorders,
    HasColorbarPosition,
    HasHeight,
    HasTitle,
    HasXRange,
)

from ._base import TreeSequencePlot

NO_PLOT_TEXT = "**Give a tree sequence to see this plot.**"
NO_EDGES_TEXT = (
    "**There are no edges to show.** With the time of the children on a "
    "log axis, edges whose child is a sample (time 0) are left out, so "
    "a tree sequence of nothing else has nothing to draw."
)
SEGMENTS_TEXT = (
    "**Edges** - Each edge is a line from the position where it starts "
    "to the position where it ends, at the time of its {end}."
)
HISTOGRAM_TEXT = (
    " The bars on the right add up the span of the edges in each time bin."
)
GRID_TEXT = (
    "**Edges** - The tree sequence has {edges:,} edges, more than the "
    "{limit:,} that are drawn one by one, so the colour of a cell is the "
    "number of edges at the time of their {end} that overlap the "
    "genomic window. Blank cells have none. To draw the edges themselves "
    "raise `max_edges`."
)
DROPPED_TEXT = (
    " {dropped:,} edges whose time is 0 or less are not shown on a log axis."
)
UNITLESS = (tskit.TIME_UNITS_UNKNOWN, tskit.TIME_UNITS_UNCALIBRATED)
# The cells of the grid of edges that are too many to draw one by one.
GRID_WINDOWS = 200
GRID_TIME_BINS = 100


class EdgePlot(
    HasHeight,
    HasTitle,
    HasXRange,
    HasBorders,
    HasColorbarPosition,
    TreeSequencePlot,
):
    """Plot the edges of a tree sequence over the genome and over time.

    Each edge is a horizontal line from the position where it starts to
    the position where it ends, at the time of its parent or of its
    child. Dense stretches of edges show where the trees differ and at
    what times. A histogram of the edge times, weighted by the span of the
    edges, can be added beside the plot.

    Drawing each edge is slow in the browser for a tree sequence with
    more than a hundred thousand edges. When there are more than
    `max_edges`, the plot shows a grid instead, where the colour of a cell
    is the number of edges that overlap a genomic window at a time in a
    time bin; the histogram is not drawn then.

    The plot is made once and updated: assign to a parameter (or use
    `param.update` for several at once) and it redraws, in code or with
    the widgets of `controls`. The node times need not be calibrated.

    Attributes:
        segments: The `EdgeSegments` widget of the drawing, or None if
            the edges are drawn as a grid or nothing is drawn.
        heatmap: The `BinnedHeatmap` widget of the grid, or None if the
            edges are drawn one by one or nothing is drawn.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(8, span=100).tree_sequence
        >>> plot = EdgePlot(ts=ts, plot_hist=True)
        >>> len(plot.segments.data)
        14
        >>> plot.max_edges = 5
        >>> plot.segments is None, plot.heatmap is None
        (True, False)
    """

    _watched = (
        "use_child_time",
        "log_time",
        "plot_hist",
        "num_bins",
        "line_width",
        "max_edges",
        "height",
        "title",
        "x_range",
        "border_left",
        "border_right",
        "colorbar_position",
    )

    use_child_time = param.Boolean(
        default=False,
        doc="Draw each edge at the time of its child, not of its parent.",
    )
    log_time = param.Boolean(
        default=True,
        doc=(
            "Draw time on a log axis. The edges whose time is not "
            "positive, such as the edges of the samples when the child "
            "time is used, are then left out."
        ),
    )
    plot_hist = param.Boolean(
        default=False,
        doc=(
            "Add a histogram of the edge times beside the plot. It is "
            "not drawn when there are more edges than `max_edges`."
        ),
    )
    num_bins = param.Integer(
        default=25,
        bounds=(1, 500),
        label="Histogram bins",
        doc="Number of time bins of the histogram.",
    )
    line_width = param.Number(
        default=1.0,
        bounds=(0.1, 20),
        doc="Width in pixels of the lines of the edges.",
    )
    max_edges = param.Integer(
        default=100_000,
        bounds=(1, None),
        doc=(
            "The most edges to draw one by one. A tree sequence with "
            "more edges is drawn as a grid of edge counts."
        ),
    )
    height = param.Integer(default=350)

    def _setup(self) -> None:
        self.segments: EdgeSegments | None = None
        self.heatmap: BinnedHeatmap | None = None

    @property
    def controls(self) -> pn.viewable.Viewable:
        """The widgets of the options."""
        options = pn.Param(
            self,
            parameters=[
                "use_child_time",
                "log_time",
                "plot_hist",
                "num_bins",
                "line_width",
                "max_edges",
            ],
            show_name=False,
            margin=0,
            sizing_mode="stretch_width",
        )
        return self._assemble(options)

    def _message(self, text: str) -> list:
        self.segments = None
        self.heatmap = None
        return [pn.pane.Markdown(text, sizing_mode="stretch_width")]

    def _ylabel(self) -> str:
        end = "child" if self.use_child_time else "parent"
        label = f"Time of edge {end}"
        if self.ts.time_units in UNITLESS:
            return label
        return f"{label} ({self.ts.time_units})"

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        if self.ts is None:
            return self._message(NO_PLOT_TEXT)
        table = edge_table(
            self.ts, self.use_child_time, positive_only=self.log_time
        )
        if table.empty:
            return self._message(NO_EDGES_TEXT)
        end = "child" if self.use_child_time else "parent"
        dropped = self.ts.num_edges - len(table)
        if len(table) <= self.max_edges:
            text = SEGMENTS_TEXT.format(end=end)
            histogram = None
            if self.plot_hist:
                histogram = edge_time_histogram(
                    table, self.num_bins, log=self.log_time
                )
                text += HISTOGRAM_TEXT
            self.heatmap = None
            self.segments = EdgeSegments(
                data=table,
                histogram=histogram,
                logy=self.log_time,
                line_width=self.line_width,
                ylabel=self._ylabel(),
                height=self.height,
                title=self.title,
                x_range=self.x_range,
                border_left=self.border_left,
                border_right=self.border_right,
            )
            drawing = self.segments
        else:
            text = GRID_TEXT.format(
                edges=len(table), limit=self.max_edges, end=end
            )
            self.segments = None
            self.heatmap = self._grid(table)
            drawing = self.heatmap
        if dropped and self.log_time:
            text += DROPPED_TEXT.format(dropped=dropped)
        return [drawing, pn.pane.Markdown(text, sizing_mode="stretch_width")]

    def _grid(self, table) -> BinnedHeatmap:
        """Count the edges in a grid of windows and time bins."""
        length = self.ts.sequence_length
        x_breaks = np.linspace(0, length, GRID_WINDOWS + 1)
        t_breaks = edge_time_breaks(
            table["time"].to_numpy(), GRID_TIME_BINS, log=self.log_time
        )
        return BinnedHeatmap(
            data=edge_coverage(table, x_breaks, t_breaks),
            xend=float(length),
            yend=float(t_breaks[-1]),
            logy=self.log_time,
            logz=True,
            xlabel="Position",
            ylabel=self._ylabel(),
            clabel="Edges",
            height=self.height,
            title=self.title,
            x_range=self.x_range,
            border_left=self.border_left,
            border_right=self.border_right,
            colorbar_position=self.colorbar_position,
        )
