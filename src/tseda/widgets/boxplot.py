"""Boxplots of the values of a windowed statistic."""

import holoviews as hv
import holoviews.plotting.bokeh  # registers the backend
import pandas as pd
import panel as pn
import param
from bokeh.models import Range
from panel.viewable import Viewer

from .curves import share_y_range

# Used for the columns that have no entry in `colors`.
DEFAULT_COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)


class WindowedBoxplots(Viewer):
    """Plot one box per series of a windowed statistic.

    Takes the same data as `WindowedCurves` (rows are windows, columns are
    series such as sample sets or pairs of sample sets) and shows the
    distribution of the window values of each series: median, quartiles,
    whiskers and outliers. Windows without a value (NaN) are left out. The
    widget only draws what it is given: it computes nothing and does not
    know about tree sequences or the datastore.

    Assign a new object to `data` or `colors` to update the plot; changing
    a DataFrame or dict in place does not trigger a redraw.

    Examples:
        >>> df = pd.DataFrame(
        ...     {"a": [1.0, 2.0, 4.0], "b": [2.0, None, 1.0]},
        ... )
        >>> widget = WindowedBoxplots(data=df)
        >>> len(widget.boxes().data)
        5
    """

    data = param.DataFrame(
        default=None,
        doc=(
            "Statistic values. Each column is one box, labelled by the "
            "column name; the values of the rows are its distribution."
        ),
    )
    colors = param.Dict(
        default={},
        doc=(
            "Mapping from column name to colour. Columns without an "
            "entry get a colour from a default palette."
        ),
    )
    height = param.Integer(default=400, bounds=(50, None), doc="Plot height")
    y_range = param.ClassSelector(
        class_=Range,
        default=None,
        doc=(
            "Bokeh range of the y axis. Give the same range to the curves "
            "of the statistic to link the two y axes. By default the plot "
            "has its own range, fitted to its data."
        ),
    )

    def __init__(self, **params):
        """Create the widget and draw the initial plot."""
        super().__init__(**params)
        # Panel links the axes of plots that have the same dimension names;
        # boxplots on other pages would add their boxes to this plot.
        self._pane = pn.pane.HoloViews(
            self.boxes(), sizing_mode="fixed", linked_axes=False
        )

    @param.depends("data", "colors", "height", "y_range", watch=True)
    def _update(self) -> None:
        self._pane.object = self.boxes()

    def _series_colors(self, names: list[str]) -> dict[str, str]:
        """Give every name its colour, from `colors` or the palette."""
        palette = {}
        for i, name in enumerate(names):
            default = DEFAULT_COLORS[i % len(DEFAULT_COLORS)]
            palette[name] = self.colors.get(name, default)
        return palette

    def boxes(self) -> hv.BoxWhisker:
        """Build the boxplot from the current parameters.

        Returns:
            `hv.BoxWhisker` with one box per column of `data` that has at
            least one value, or an empty plot (axes only) if there is no
            data.
        """
        series = hv.Dimension("series")
        value = hv.Dimension("value")
        if self.data is None or self.data.shape[1] == 0:
            names: list[str] = []
            long = pd.DataFrame({"series": [], "value": []})
        else:
            names = [str(name) for name in self.data.columns]
            frame = self.data.copy()
            frame.columns = names
            long = frame.melt(var_name="series", value_name="value").dropna()
        shown = [name for name in names if name in set(long["series"])]
        plot = hv.BoxWhisker(long, series, value).opts(
            box_color="series",
            cmap=self._series_colors(shown),
            xlabel="",
            ylabel="",
            xrotation=45,
            show_legend=False,
            height=self.height,
            width=max(120, 60 * len(shown) + 60),
        )
        if self.y_range is not None:
            plot = plot.opts(hooks=[share_y_range(self.y_range)])
        return plot

    def __panel__(self) -> pn.pane.HoloViews:
        """Return the pane that Panel displays for this widget."""
        return self._pane
