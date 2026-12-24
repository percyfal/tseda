"""Stacked area widget."""

import numpy as np
import pandas as pd
import panel as pn
import param
from bokeh.models import BasicTickFormatter, Range
from bokeh.plotting import figure as bokeh_figure
from panel.viewable import Viewer

from ._helpers import (
    LEGEND_POSITIONS,
    check_unique_text,
    place_legend,
    series_colors,
)


class StackedArea(Viewer):
    """Plot proportions along the genome as stacked areas.

    Each row of `data` is a window and each column one stacked area. The
    value of a window is drawn as a flat block from the start to the end
    of the window, so windows of any width, and a single window, are
    shown as they are. Missing values (NaN) are drawn as zero, so a
    window where all values are missing is left empty. The widget only
    draws what it is given: it computes nothing and does not know about
    tree sequences or the datastore.

    Assign a new object to `data` or `colors` to update the plot;
    changing them in place does not trigger a redraw.

    Examples:
        >>> import pandas as pd
        >>> index = pd.MultiIndex.from_tuples(
        ...     [(0, 10), (10, 20)], names=["start", "end"]
        ... )
        >>> df = pd.DataFrame(
        ...     {"x": [0.2, 0.9], "y": [0.8, 0.1]}, index=index
        ... )
        >>> widget = StackedArea(data=df)
        >>> source = widget.figure().renderers[0].data_source
        >>> source.data["x"]
        [0, 10, 10, 20]
    """

    data = param.DataFrame(
        default=None,
        doc=(
            "Values to plot. Rows are windows, indexed by a two-level "
            "(start, end) MultiIndex of increasing, non-overlapping "
            "windows; columns are the stacked areas."
        ),
    )
    colors = param.Dict(
        default={},
        doc=(
            "Colour of each column of `data`, keyed by column label. "
            "Columns without an entry get a colour from a default palette."
        ),
    )
    xlabel = param.String(default="Position", doc="x axis label")
    ylabel = param.String(default="Proportion", doc="y axis label")
    title = param.String(default="", doc="Plot title")
    legend_position = param.Selector(
        default="right",
        objects=LEGEND_POSITIONS,
        doc="Where to place the legend.",
    )
    height = param.Integer(default=300, bounds=(50, None), doc="Plot height")
    x_range = param.ClassSelector(
        class_=Range,
        default=None,
        doc=(
            "Bokeh range of the x axis. Give the same range to several "
            "widgets to link their x axes: zooming or panning one does the "
            "same in the others. By default each plot has its own range, "
            "fitted to its data."
        ),
    )

    def __init__(self, **params):
        """Create the widget and draw the initial plot."""
        super().__init__(**params)
        self._pane = pn.pane.Bokeh(sizing_mode="stretch_width")
        self._pane.object = self.figure()

    @param.depends(
        "data",
        "colors",
        "title",
        "legend_position",
        "xlabel",
        "ylabel",
        "height",
        "x_range",
        watch=True,
    )
    def _update(self) -> None:
        self._pane.object = self.figure()

    def figure(self) -> bokeh_figure:
        """Build the plot from the current parameters.

        Returns:
            Bokeh figure with one stacked area per column of `data`, or an
            empty figure (axes only) if there is no data.

        Raises:
            ValueError: If `data` does not have a two-level (start, end)
                index of increasing, non-overlapping windows, or if two
                columns have the same label once converted to text.
        """
        fig = self._empty_figure()
        if self.data is None or self.data.size == 0:
            return fig
        frame: pd.DataFrame = self.data
        _check_data(frame)
        names = {f"s{i}": column for i, column in enumerate(frame.columns)}
        x, values = _step_layout(frame)
        source = {"x": x}
        for i, name in enumerate(names):
            source[name] = values[:, i].tolist()
        colors = series_colors(list(names.values()), self.colors)
        fig.varea_stack(
            list(names),
            x="x",
            source=source,
            color=colors,
            legend_label=[str(column) for column in names.values()],
            fill_alpha=0.5,
        )
        place_legend(fig, self.legend_position)
        return fig

    def _empty_figure(self) -> bokeh_figure:
        range_options = (
            {} if self.x_range is None else {"x_range": self.x_range}
        )
        fig = bokeh_figure(
            **range_options,
            height=self.height,
            sizing_mode="stretch_width",
            tools="xpan,xwheel_zoom,box_select,save,reset",
            title=self.title or None,
            x_axis_label=self.xlabel,
            y_axis_label=self.ylabel,
            y_range=(0, 1),
        )
        fig.xaxis.formatter = BasicTickFormatter(use_scientific=False)
        fig.grid.grid_line_color = None
        fig.outline_line_color = "black"
        fig.axis.major_label_text_font_size = "12pt"
        fig.axis.axis_label_text_font_size = "14pt"
        return fig

    def __panel__(self) -> pn.pane.Bokeh:
        """Return the pane that Panel displays for this widget."""
        return self._pane


def _step_layout(data: pd.DataFrame) -> tuple[list, np.ndarray]:
    """Return the polygon vertices of the stacked areas.

    Each window becomes two vertices, at its start and at its end, with
    the same values. Where the next window does not start at the end of
    the previous one, zero-valued vertices keep the gap empty. NaN is
    replaced by zero.

    Args:
        data: Values with a (start, end) index, one column per area.

    Returns:
        The x coordinates, and an array with one row per x coordinate and
        one column per column of `data`.
    """
    starts = data.index.get_level_values(0).to_numpy()
    ends = data.index.get_level_values(1).to_numpy()
    values = data.fillna(0.0).to_numpy(dtype=float)
    zeros = np.zeros(values.shape[1])
    x: list = []
    rows: list[np.ndarray] = []
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        if i > 0 and start > ends[i - 1]:
            x += [ends[i - 1], start]
            rows += [zeros, zeros]
        x += [start, end]
        rows += [values[i], values[i]]
    return np.array(x).tolist(), np.array(rows)


def _check_data(data: pd.DataFrame) -> None:
    """Check the index and column labels of non-empty `data`."""
    if data.index.nlevels != 2:
        raise ValueError(
            "StackedArea data needs a two-level (start, end) index; "
            f"got {data.index.nlevels} level(s)"
        )
    starts = data.index.get_level_values(0).to_numpy(dtype=float)
    ends = data.index.get_level_values(1).to_numpy(dtype=float)
    if (
        not np.all(np.isfinite(starts))
        or not np.all(np.isfinite(ends))
        or np.any(ends <= starts)
        or np.any(starts[1:] < ends[:-1])
    ):
        raise ValueError(
            "StackedArea windows must be finite, have start < end, and be "
            "increasing and non-overlapping"
        )
    check_unique_text([str(c) for c in data.columns], "StackedArea", "column")
