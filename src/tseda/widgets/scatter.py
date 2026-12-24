"""Scatter plot widget."""

import holoviews as hv
import holoviews.plotting.bokeh  # registers the backend
import panel as pn
import param
from panel.viewable import Viewer

from ._helpers import (
    LEGEND_POSITIONS,
    holoviews_legend_position,
    series_colors,
)


class Scatter(Viewer):
    """Plot two columns of a table as points, coloured by group.

    The widget only draws what it is given: it computes nothing and does
    not know about tree sequences or the datastore. Each row of `data` is
    one point; the rows of a group share a colour and a legend entry. Groups
    are told apart by their text, so `1` and `"1"` are one group.

    Assign a new object to `data` or `colors` to update the plot; changing
    a DataFrame or dict in place does not trigger a redraw.

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame(
        ...     {"PC1": [0.0, 1.0, 2.0], "PC2": [1.0, 0.0, 1.0],
        ...      "set": ["a", "a", "b"]}
        ... )
        >>> widget = Scatter(data=df, x="PC1", y="PC2", group="set")
        >>> list(widget.scatter().keys())
        ['a', 'b']
    """

    data = param.DataFrame(
        default=None,
        doc=(
            "Points to plot, one per row. The columns named by `x`, `y` "
            "and `group` must exist."
        ),
    )
    x = param.String(default="x", doc="Column of the x coordinates")
    y = param.String(default="y", doc="Column of the y coordinates")
    group = param.String(
        default="group",
        doc="Column of the group of each point, which gives its colour",
    )
    hover = param.List(
        default=[],
        doc="Names of columns to show in the tooltip of a point",
    )
    colors = param.Dict(
        default={},
        doc=(
            "Mapping from group to colour. A group without an entry gets "
            "a colour from a default palette."
        ),
    )
    grouplabel = param.String(
        default="", doc="Legend title; default the name of the group column"
    )
    title = param.String(default="", doc="Plot title")
    legend_position = param.Selector(
        default="right",
        objects=LEGEND_POSITIONS,
        doc="Where to place the legend.",
    )
    xlabel = param.String(default="", doc="x axis label; default the column")
    ylabel = param.String(default="", doc="y axis label; default the column")
    height = param.Integer(default=400, bounds=(50, None), doc="Plot height")
    size = param.Integer(default=8, bounds=(1, None), doc="Size of a point")

    def __init__(self, **params):
        """Create the widget and draw the initial plot."""
        super().__init__(**params)
        self._pane = pn.pane.HoloViews(
            self.scatter(), sizing_mode="stretch_width"
        )

    @param.depends(
        "data",
        "x",
        "y",
        "group",
        "hover",
        "colors",
        "grouplabel",
        "title",
        "legend_position",
        "xlabel",
        "ylabel",
        "height",
        "size",
        watch=True,
    )
    def _update(self) -> None:
        self._pane.object = self.scatter()

    def scatter(self) -> hv.NdOverlay:
        """Build the plot from the current parameters.

        Returns:
            `hv.NdOverlay` of one `hv.Scatter` per group, keyed by the
            text of the group, in order of first appearance. Empty (axes
            only) if there is no data.

        Raises:
            ValueError: If a named column is missing.
        """
        kdims = [hv.Dimension(self.x, label=self.xlabel or self.x)]
        vdims = [hv.Dimension(self.y, label=self.ylabel or self.y)]
        vdims += [hv.Dimension(name) for name in self.hover]
        if self.data is None or self.data.empty:
            return self._overlay({})
        self._check_columns()
        groups = self.data[self.group].astype(str)
        names = list(dict.fromkeys(groups))
        colors = series_colors(names, self._text_colors())
        # The same column may be on both axes.
        columns = list(dict.fromkeys([self.x, self.y, *self.hover]))
        elements = {
            name: hv.Scatter(
                self.data.loc[groups == name, columns],
                kdims=kdims,
                vdims=vdims,
                label=name,
            ).opts(color=color, size=self.size, tools=["hover"])
            for name, color in zip(names, colors, strict=True)
        }
        return self._overlay(elements)

    def _text_colors(self) -> dict[str, str]:
        return {str(group): color for group, color in self.colors.items()}

    def _check_columns(self) -> None:
        wanted = [self.x, self.y, self.group, *self.hover]
        missing = [name for name in wanted if name not in self.data.columns]
        if missing:
            raise ValueError(f"Scatter data has no column {missing}")

    def _overlay(self, elements: dict) -> hv.NdOverlay:
        group = hv.Dimension("group", label=self.grouplabel or self.group)
        return hv.NdOverlay(elements, kdims=[group], sort=False).opts(
            title=self.title,
            legend_position=holoviews_legend_position(self.legend_position),
            height=self.height,
            responsive=True,
        )

    def __panel__(self) -> pn.pane.HoloViews:
        """Return the pane that Panel displays for this widget."""
        return self._pane
