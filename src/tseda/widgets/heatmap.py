"""Heatmap widget."""

from collections import Counter

import colorcet as cc
import holoviews as hv
import holoviews.plotting.bokeh  # registers the backend
import numpy as np
import pandas as pd
import panel as pn
import param
from panel.viewable import Viewer


class Heatmap(Viewer):
    """Plot a table of values as a heatmap.

    The widget only draws what it is given: it computes nothing and does
    not know about tree sequences or the datastore. Each cell of `data` is
    one colour-coded square, so the same widget serves a square matrix
    (Fst between sample sets) and a rectangular table (mean GNN per focal
    group and sample set).

    Assign a new object to `data` to update the plot; changing a DataFrame
    in place does not trigger a redraw.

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
    height = param.Integer(default=300, bounds=(50, None), doc="Plot height")

    def __init__(self, **params):
        """Create the widget and draw the initial plot."""
        super().__init__(**params)
        self._pane = pn.pane.HoloViews(
            self.heatmap(), sizing_mode="stretch_width"
        )

    @param.depends(
        "data", "cmap", "xlabel", "ylabel", "clabel", "height", watch=True
    )
    def _update(self) -> None:
        self._pane.object = self.heatmap()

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
        return element.opts(
            cmap=self.cmap,
            colorbar=True,
            clabel=self.clabel,
            tools=["hover"],
            xlabel=self.xlabel,
            ylabel=self.ylabel,
            height=self.height,
            responsive=True,
        )

    def __panel__(self) -> pn.pane.HoloViews:
        """Return the pane that Panel displays for this widget."""
        return self._pane


def _labels(labels: pd.Index, axis: str) -> list[str]:
    """Return axis labels as text, which must be unique."""
    text = [str(label) for label in labels]
    counts = Counter(text)
    duplicates = sorted(label for label, n in counts.items() if n > 1)
    if duplicates:
        raise ValueError(
            f"Heatmap {axis} labels must be unique once converted to "
            f"text; duplicated: {duplicates}"
        )
    return text


def _as_float_array(data: pd.DataFrame) -> np.ndarray:
    """Convert to floats, treating `pd.NA` like NaN; `data` is unchanged."""
    return data.where(data.notna(), float("nan")).to_numpy(dtype=float)
