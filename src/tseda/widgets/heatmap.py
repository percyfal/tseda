"""Heatmap widget."""

import colorcet as cc
import holoviews as hv
import holoviews.plotting.bokeh  # registers the backend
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
    clabel = param.String(default="value", doc="Colour bar label")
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
        """
        column = hv.Dimension("column")
        row = hv.Dimension("row")
        value = hv.Dimension("value", label=self.clabel)
        if self.data is None or self.data.size == 0:
            element = hv.HeatMap([], kdims=[column, row], vdims=[value])
        else:
            element = hv.HeatMap(
                {
                    "column": [str(label) for label in self.data.columns],
                    "row": [str(label) for label in self.data.index],
                    "value": self.data.to_numpy(dtype=float),
                },
                kdims=[column, row],
                vdims=[value],
            )
        return element.opts(
            cmap=self.cmap,
            colorbar=True,
            tools=["hover"],
            xlabel=self.xlabel,
            ylabel=self.ylabel,
            height=self.height,
            responsive=True,
        )

    def __panel__(self) -> pn.pane.HoloViews:
        """Return the pane that Panel displays for this widget."""
        return self._pane
