"""Heatmap with numeric axes."""

import colorcet as cc
import holoviews as hv
import holoviews.plotting.bokeh  # registers the backend
import numpy as np
import pandas as pd
import panel as pn
import param
from panel.viewable import Viewer

from ._options import (
    HasBorders,
    HasColorbarPosition,
    HasHeight,
    HasTitle,
    HasXRange,
)
from .curves import set_borders, share_x_range


class BinnedHeatmap(
    HasHeight,
    HasTitle,
    HasXRange,
    HasBorders,
    HasColorbarPosition,
    Viewer,
):
    """Plot values in bins along two numeric axes as a heatmap.

    Where `Heatmap` shows text labels, this widget draws a table whose
    rows are bins on a numeric y axis and whose columns are bins on a
    numeric x axis, for example genomic windows against time bins. Each
    cell is a rectangle that spans its bin; the bins need not be equally
    wide. The widget only draws what it is given and computes nothing.

    Assign a new object to `data` to update the plot; changing a DataFrame
    in place does not trigger a redraw.

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame(
        ...     [[1.0, 2.0], [3.0, 4.0]],
        ...     index=[1.0, 10.0],
        ...     columns=[0.0, 50.0],
        ... )
        >>> widget = BinnedHeatmap(data=df, xend=100.0, yend=100.0)
        >>> widget.heatmap().kdims[0].name
        'x'
    """

    data = param.DataFrame(
        default=None,
        doc=(
            "Values to plot. Each column label is the start of a bin on "
            "the x axis and each index label the start of a bin on the y "
            "axis; both must be numbers in increasing order. Missing "
            "values are left blank."
        ),
    )
    xend = param.Number(
        default=None,
        allow_None=True,
        doc=(
            "End of the last bin on the x axis. By default the last bin "
            "is as wide as the one before it."
        ),
    )
    yend = param.Number(
        default=None,
        allow_None=True,
        doc=(
            "End of the last bin on the y axis. By default the last bin "
            "is as wide as the one before it (a ratio, on a log axis)."
        ),
    )
    cmap = param.Parameter(
        default=cc.bgy,
        doc="Colour map: a name or a list of colours.",
    )
    logy = param.Boolean(default=False, doc="Draw the y axis on a log scale.")
    logz = param.Boolean(default=False, doc="Colour on a log scale.")
    xlabel = param.String(default="", doc="x axis label")
    ylabel = param.String(default="", doc="y axis label")
    clabel = param.String(default="", doc="Colour bar title")
    height = param.Integer(default=300)

    def __init__(self, **params):
        """Create the widget and draw the initial plot."""
        super().__init__(**params)
        self._pane = pn.pane.HoloViews(
            self.heatmap(), sizing_mode="stretch_width"
        )

    @param.depends(
        "data",
        "xend",
        "yend",
        "cmap",
        "logy",
        "logz",
        "title",
        "xlabel",
        "ylabel",
        "clabel",
        "height",
        "x_range",
        "border_left",
        "border_right",
        "colorbar_position",
        watch=True,
    )
    def _update(self) -> None:
        self._pane.object = self.heatmap()

    def heatmap(self) -> hv.QuadMesh:
        """Build the heatmap from the current parameters.

        Returns:
            `hv.QuadMesh` with one cell per entry of `data`, or an empty
            one (axes only) if there is no data.

        Raises:
            ValueError: If the bins are not numbers in increasing order, or
                an end is not beyond the last bin.
        """
        value = hv.Dimension("value", label=self.clabel or "value")
        kdims = [hv.Dimension("x"), hv.Dimension("y")]
        if self.data is None or self.data.size == 0:
            element = hv.QuadMesh([], kdims=kdims, vdims=[value])
        else:
            xedges = _edges(self.data.columns, self.xend, "x", False)
            yedges = _edges(self.data.index, self.yend, "y", self.logy)
            values = self.data.to_numpy(dtype=float, na_value=np.nan)
            if self.logz:
                # A log colour scale cannot show zero or negative values.
                values = np.where(values > 0, values, np.nan)
            element = hv.QuadMesh(
                (xedges, yedges, values), kdims=kdims, vdims=[value]
            )
        return element.opts(
            cmap=self.cmap,
            colorbar=True,
            logy=self.logy,
            logz=self.logz,
            title=self.title,
            clabel=self.clabel,
            tools=["hover"],
            xlabel=self.xlabel,
            ylabel=self.ylabel,
            height=self.height,
            responsive=True,
            colorbar_position=self.colorbar_position,
            hooks=self._hooks(),
        )

    def _hooks(self) -> list:
        """Return the hooks for the shared range and the borders."""
        hooks = []
        if self.x_range is not None:
            hooks.append(share_x_range(self.x_range))
        if self.border_left is not None or self.border_right is not None:
            hooks.append(set_borders(self.border_left, self.border_right))
        return hooks

    def __panel__(self) -> pn.pane.HoloViews:
        """Return the pane that Panel displays for this widget."""
        return self._pane


def _edges(
    starts: pd.Index, end: float | None, axis: str, log: bool
) -> np.ndarray:
    """Return the edges of the bins that start at `starts`.

    Raises:
        ValueError: If the starts are not numbers in increasing order, a
            single bin has no end, the end is not a finite number or the
            end is not beyond the last start.
    """
    try:
        edges = np.asarray(starts, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"The bins of the {axis} axis must be numbers"
        ) from error
    if not np.all(np.isfinite(edges)):
        raise ValueError(f"The bins of the {axis} axis must be finite")
    if len(edges) > 1 and not np.all(np.diff(edges) > 0):
        raise ValueError(
            f"The bins of the {axis} axis must be in increasing order"
        )
    if log and np.any(edges <= 0):
        raise ValueError(
            f"The bins of the {axis} axis must be positive on a log scale"
        )
    if end is None:
        if len(edges) == 1:
            raise ValueError(f"The end of the {axis} axis is needed")
        if log:
            # in logs: neither the square nor the ratio can over- or underflow
            end = np.exp(2 * np.log(edges[-1]) - np.log(edges[-2]))
        else:
            end = edges[-1] + edges[-1] - edges[-2]
    try:
        end = float(end)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"The end of the {axis} axis must be a number"
        ) from error
    if not np.isfinite(end):
        raise ValueError(f"The end of the {axis} axis must be finite")
    if not end > edges[-1]:
        raise ValueError(
            f"The end of the {axis} axis must be beyond the last bin"
        )
    return np.append(edges, end)
