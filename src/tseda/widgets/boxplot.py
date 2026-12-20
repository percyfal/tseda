"""Boxplots of the values of a windowed statistic."""

import holoviews as hv
import holoviews.plotting.bokeh  # registers the backend
import numpy as np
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


def boxplot_width(count: int) -> int:
    """Return the width in pixels of a boxplot with `count` boxes."""
    return max(120, 60 * count + 60)


class WindowedBoxplots(Viewer):
    """Plot one box per series of a windowed statistic.

    Takes the same data as `WindowedCurves` (rows are windows, columns are
    series such as sample sets or pairs of sample sets) and shows the
    distribution of the window values of each series: median, quartiles,
    whiskers and outliers. Windows without a finite value (NaN or infinite) are
    left out. The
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

    def _labels(self) -> list[str]:
        """Return the label of each column, which names its box.

        This is the column name as text. If the text of a column is already
        taken (for example `1` and `"1"`), a number is added, so that no two
        columns share a box.
        """
        labels: list[str] = []
        for name in self.data.columns:
            label = str(name)
            count = 1
            while label in labels:
                count += 1
                label = f"{name} ({count})"
            labels.append(label)
        return labels

    def _values(self, labels: list[str]) -> pd.DataFrame:
        """Return the finite values, one row per value, labelled by box.

        The table is built from the values and not with `DataFrame.melt`, so
        that a column may have any name (`melt` fails for one called
        "value").
        """
        values = self.data.to_numpy(dtype=float)
        long = pd.DataFrame(
            {
                "series": np.repeat(labels, values.shape[0]),
                "value": values.T.ravel(),
            }
        )
        return long[np.isfinite(long["value"])]

    def boxes(self) -> hv.BoxWhisker:
        """Build the boxplot from the current parameters.

        Returns:
            `hv.BoxWhisker` with one box per column of `data` that has at
            least one finite value, or an empty plot (axes only) if there is
            no data.
        """
        series = hv.Dimension("series")
        value = hv.Dimension("value")
        if self.data is None or self.data.shape[1] == 0:
            long = pd.DataFrame({"series": [], "value": []})
            colors: dict[str, str] = {}
        else:
            labels = self._labels()
            long = self._values(labels)
            present = set(long["series"])
            # The colour is looked up by the name of the column, as the
            # curves do, and not by its label.
            colors = {}
            for name, label in zip(self.data.columns, labels, strict=True):
                if label in present:
                    default = DEFAULT_COLORS[len(colors) % len(DEFAULT_COLORS)]
                    colors[label] = self.colors.get(name, default)
        plot = hv.BoxWhisker(long, series, value).opts(
            box_color="series",
            cmap=colors,
            xlabel="",
            ylabel="",
            xrotation=45,
            show_legend=False,
            height=self.height,
            width=boxplot_width(len(colors)),
        )
        if self.y_range is not None:
            plot = plot.opts(hooks=[share_y_range(self.y_range)])
        return plot

    def __panel__(self) -> pn.pane.HoloViews:
        """Return the pane that Panel displays for this widget."""
        return self._pane
