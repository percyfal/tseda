"""Heatmap widget."""

import colorcet as cc
import holoviews as hv
import holoviews.plotting.bokeh  # registers the backend
import numpy as np
import pandas as pd
import panel as pn
import param
from bokeh.events import Reset
from bokeh.models import CustomJS, Range1d
from bokeh.plotting import figure as bokeh_figure
from panel.viewable import Viewer

from ._helpers import check_unique_text
from ._options import HasHeight, HasTitle

SEGMENT_COLUMNS = ("position0", "height0", "position1", "height1")

# The room that the figure of the heatmap and that of the dendrogram leave
# above and below their plot areas, so that the two line up: it is larger
# than a title and than the tick labels and the label of the x axis.
BORDER_TOP = 50
BORDER_BOTTOM = 80


class Heatmap(HasHeight, HasTitle, Viewer):
    """Plot a table of values as a heatmap.

    The widget only draws what it is given: it computes nothing and does
    not know about tree sequences or the datastore. Each cell of `data` is
    one colour-coded square, so the same widget serves a square matrix
    (Fst between sample sets) and a rectangular table (mean GNN per focal
    group and sample set).

    With a `dendrogram` the rows are drawn beside a tree that shows how
    they cluster. The widget only draws it: the rows of `data` must already
    be in the order of its leaves. `height` is then the height of the plot
    area, the squares, so that the leaves line up with the rows, and not of
    the whole figure.

    Assign a new object to `data` or `dendrogram` to update the plot;
    changing a DataFrame in place does not trigger a redraw.

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame(
        ...     [[0.1, 0.9], [0.8, 0.2]],
        ...     index=["a", "b"],
        ...     columns=["x", "y"],
        ... )
        >>> widget = Heatmap(data=df)
        >>> widget.heatmap().kdims[0].name
        'column'
    """

    data = param.DataFrame(
        default=None,
        doc=(
            "Values to plot. Column labels give the x axis, index labels "
            "the y axis, in the order given. Labels are shown as text."
        ),
    )
    cmap = param.Parameter(
        default=cc.bgy,
        doc="Colour map: a name or a list of colours.",
    )
    xlabel = param.String(default="", doc="x axis label")
    ylabel = param.String(default="", doc="y axis label")
    clabel = param.String(default="", doc="Colour bar title")
    height = param.Integer(default=300)
    dendrogram = param.DataFrame(
        default=None,
        doc=(
            "The line segments of a dendrogram of the rows, drawn to the "
            "left of the heatmap, or None. One row for each segment, with "
            "the columns `position0`, `height0`, `position1` and "
            "`height1`: a position is along the rows, where the row `i` "
            "(counted from the bottom, in the order of `data`) is at "
            "`i + 0.5`, and a height is the distance at which branches "
            "join, 0 at the rows."
        ),
    )
    dendrogram_width = param.Integer(
        default=150,
        bounds=(20, None),
        doc="Width in pixels of the dendrogram.",
    )

    def __init__(self, **params):
        """Create the widget and draw the initial plot."""
        super().__init__(**params)
        self._tree = self._tree_or_none()
        # Panel links the axes of panes with the same dimensions by sharing
        # one range between them. That would make two heatmaps zoom together
        # (their rows are not the same sets), and the link to the dendrogram
        # would stay on the range that Panel replaces.
        self._pane = pn.pane.HoloViews(
            self.heatmap(), sizing_mode="stretch_width", linked_axes=False
        )
        self._tree_pane = pn.pane.Bokeh()
        self._layout = pn.Row(margin=0, sizing_mode="stretch_width")
        self._show()

    @param.depends(
        "data",
        "cmap",
        "title",
        "xlabel",
        "ylabel",
        "clabel",
        "height",
        "dendrogram",
        "dendrogram_width",
        watch=True,
    )
    def _update(self) -> None:
        # The figure of the dendrogram first: the heatmap links its zoom to it.
        self._tree = self._tree_or_none()
        self._pane.object = self.heatmap()
        self._show()

    def _tree_or_none(self) -> bokeh_figure | None:
        """Return the figure of the dendrogram, or None without one."""
        return None if self.dendrogram is None else self.tree_figure()

    def _show(self) -> None:
        """Put the dendrogram, if there is one, beside the heatmap."""
        if self._tree is None:
            self._layout[:] = [self._pane]
            return
        self._tree_pane.object = self._tree
        self._layout[:] = [self._tree_pane, self._pane]

    def tree_figure(self) -> bokeh_figure:
        """Build the figure of the dendrogram from the current parameters.

        Returns:
            Bokeh figure with the segments of `dendrogram`, whose plot area
            has the height of that of the heatmap, with the largest height
            at the left and 0 beside the heatmap.

        Raises:
            ValueError: If there is no `dendrogram`, or it lacks one of
                the columns `position0`, `height0`, `position1` and
                `height1`.
        """
        segments = self.dendrogram
        if segments is None:
            raise ValueError("There is no dendrogram to draw")
        missing = [c for c in SEGMENT_COLUMNS if c not in segments.columns]
        if missing:
            raise ValueError(f"The dendrogram needs the columns {missing}")
        rows = 0 if self.data is None else len(self.data)
        if len(segments):
            rows = max(
                rows,
                int(np.ceil(segments[["position0", "position1"]].max().max())),
            )
            top = float(segments[["height0", "height1"]].max().max())
            if top <= 0:
                # All rows are at distance 0: the range needs a width.
                top = 1.0
        else:
            top = 1.0
        figure = bokeh_figure(
            width=self.dendrogram_width,
            frame_height=self.height,
            x_range=Range1d(top * 1.05, 0),
            y_range=Range1d(
                0, max(rows, 1), reset_start=0, reset_end=max(rows, 1)
            ),
            toolbar_location=None,
            tools="",
            min_border_top=BORDER_TOP,
            min_border_bottom=BORDER_BOTTOM,
            min_border_left=0,
            min_border_right=0,
        )
        figure.segment(
            x0="height0",
            y0="position0",
            x1="height1",
            y1="position1",
            source=segments[list(SEGMENT_COLUMNS)],
            line_color="#444444",
            line_width=1.5,
        )
        figure.axis.visible = False
        figure.grid.visible = False
        figure.outline_line_color = None
        return figure

    def heatmap(self) -> hv.HeatMap:
        """Build the heatmap from the current parameters.

        Returns:
            `hv.HeatMap` with one cell per entry of `data`, or an empty
            heatmap (axes only) if there is no data.

        Raises:
            ValueError: If two column labels, or two index labels, are
                the same once converted to text.
        """
        # A dimension label cannot be empty; the colour bar title is
        # set separately through the `clabel` option below.
        value = hv.Dimension("value", label=self.clabel or "value")
        if self.data is None or self.data.size == 0:
            kdims = [hv.Dimension("column"), hv.Dimension("row")]
            element = hv.HeatMap([], kdims=kdims, vdims=[value])
        else:
            columns = _labels(self.data.columns, "column")
            rows = _labels(self.data.index, "index")
            # Fixing `values` keeps the axes in the order given;
            # otherwise HoloViews may sort them.
            kdims = [
                hv.Dimension("column", values=columns),
                hv.Dimension("row", values=rows),
            ]
            element = hv.HeatMap(
                {
                    "column": columns,
                    "row": rows,
                    "value": _as_float_array(self.data),
                },
                kdims=kdims,
                vdims=[value],
            )
        options = {
            "cmap": self.cmap,
            "colorbar": True,
            "title": self.title,
            "clabel": self.clabel,
            "tools": ["hover"],
            "xlabel": self.xlabel,
            "ylabel": self.ylabel,
            "responsive": True,
        }
        if self.dendrogram is None:
            options["height"] = self.height
        else:
            # Same plot area, and room above and below, as the dendrogram.
            options["frame_height"] = self.height
            options["hooks"] = [
                _set_vertical_borders,
                _link_zoom_to(self._tree),
            ]
        return element.opts(**options)

    def __panel__(self) -> pn.Row:
        """Return the layout that Panel displays for this widget."""
        return self._layout


_COPY_Y_RANGE = """
target.start = source.start;
target.end = source.end;
"""
_RESET_Y_RANGE = """
target.start = target.reset_start;
target.end = target.reset_end;
"""


def _link_zoom_to(tree: bokeh_figure | None):
    """Return a HoloViews hook that makes the dendrogram follow the zoom.

    The vertical range of the heatmap is categorical: row `i` is at
    `i + 0.5`, as the leaves of the dendrogram are, so when the range of the
    heatmap changes in the browser, the dendrogram gets the same one, and it
    is reset with the heatmap.
    """

    def hook(plot, element) -> None:
        if tree is None:
            return
        source = plot.handles["y_range"]
        callback = CustomJS(
            args={"source": source, "target": tree.y_range}, code=_COPY_Y_RANGE
        )
        source.js_on_change("start", callback)
        source.js_on_change("end", callback)
        # The reset tool does not tell the range that it changed.
        reset = CustomJS(args={"target": tree.y_range}, code=_RESET_Y_RANGE)
        plot.handles["plot"].js_on_event(Reset, reset)

    return hook


def _set_vertical_borders(plot, element) -> None:
    """HoloViews hook: leave the room that the dendrogram leaves."""
    figure = plot.handles["plot"]
    figure.min_border_top = BORDER_TOP
    figure.min_border_bottom = BORDER_BOTTOM


def _labels(labels: pd.Index, axis: str) -> list[str]:
    """Return axis labels as text, which must be unique."""
    text = [str(label) for label in labels]
    check_unique_text(text, "Heatmap", axis)
    return text


def _as_float_array(data: pd.DataFrame) -> np.ndarray:
    """Convert to floats, treating `pd.NA` like NaN; `data` is unchanged."""
    return data.where(data.notna(), float("nan")).to_numpy(dtype=float)
