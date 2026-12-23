"""Grid of density curves, one panel per row and column value."""

import html
import re

import holoviews as hv
import holoviews.plotting.bokeh  # registers the backend
import pandas as pd
import panel as pn
import param
from panel.viewable import Viewer

from ._helpers import series_colors

SAFE_COLOR = re.compile(
    r"^(#[0-9a-fA-F]{3,8}|[a-zA-Z]+|(rgb|hsl)a?\([0-9 ,.%/]+\))$"
)
"""A CSS colour that can go in a style attribute: hex, name, rgb() or hsl()."""

FALLBACK_COLOR = "#888888"


def css_color(color: str) -> str:
    """Return `color` if it is a plain CSS colour, else a neutral grey.

    Examples:
        >>> css_color("#ff0000")
        '#ff0000'
        >>> css_color("rgb(1, 2, 3)")
        'rgb(1, 2, 3)'
        >>> css_color("red;position:fixed")
        '#888888'
    """
    return color if SAFE_COLOR.match(color) else FALLBACK_COLOR


class DensityGrid(Viewer):
    """Draw density curves in a grid of panels, coloured by group.

    The widget only draws what it is given: it computes nothing and does
    not know about tree sequences or the datastore. Each row of `data` is
    one point of a curve. The rows with the same value in the `row` and
    `column` columns belong to the same panel; in a panel the points of a
    group form one curve. Panels, groups, rows and columns are told apart
    by their text and kept in order of first appearance. Panels are laid
    out row by row, each titled `<row>, <column>` and with its own axes. A
    legend of the groups is shown below the grid, as the panels share the
    colours.

    Assign a new object to `data` or `colors` to update the plot; changing
    a DataFrame or dict in place does not trigger a redraw.

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame(
        ...     {"row": ["site"] * 4, "column": ["1", "1", "2", "2"],
        ...      "group": ["a", "b", "a", "b"],
        ...      "x": [0.0, 1.0, 0.0, 1.0], "y": [1.0, 0.0, 1.0, 0.0]}
        ... )
        >>> panels = DensityGrid(data=df).panels()
        >>> [panel.label for panel in panels]
        ['site, 1', 'site, 2']
    """

    data = param.DataFrame(
        default=None,
        doc=(
            "Points of the curves, one per row. The columns named by "
            "`row`, `column`, `group`, `x` and `y` must exist."
        ),
    )
    row = param.String(default="row", doc="Column of the row of the panel")
    column = param.String(
        default="column", doc="Column of the column of the panel"
    )
    group = param.String(
        default="group",
        doc="Column of the group of each point, which gives its colour",
    )
    rows = param.List(
        default=None,
        allow_None=True,
        doc=(
            "Rows of panels, as text, in order. By default the values of "
            "the `row` column in order of appearance. Give them to keep an "
            "empty panel for a row that has no points."
        ),
    )
    columns = param.List(
        default=None,
        allow_None=True,
        doc=(
            "Columns of panels, as text, in order. By default the values "
            "of the `column` column in order of appearance. Give them to "
            "keep an empty panel for a column that has no points."
        ),
    )
    x = param.String(default="x", doc="Column of the x coordinates")
    y = param.String(default="y", doc="Column of the y coordinates")
    colors = param.Dict(
        default={},
        doc=(
            "Mapping from group to colour. A group without an entry gets "
            "a colour from a default palette."
        ),
    )
    xlabel = param.String(default="", doc="x axis label; default the column")
    ylabel = param.String(default="Density", doc="y axis label")
    width = param.Integer(default=300, bounds=(50, None), doc="Panel width")
    height = param.Integer(default=200, bounds=(50, None), doc="Panel height")

    _redraws = (
        "data",
        "row",
        "column",
        "group",
        "rows",
        "columns",
        "x",
        "y",
        "colors",
        "xlabel",
        "ylabel",
        "width",
        "height",
    )

    def __init__(self, **params):
        """Create the widget and draw the initial plot."""
        super().__init__(**params)
        self._pane = pn.pane.HoloViews(self.panels())
        self._legend = pn.pane.HTML(self._legend_html())
        self._layout = pn.Column(self._pane, self._legend, margin=0)
        self.param.watch(self._update, list(self._redraws))

    def _update(self, *events) -> None:
        self._pane.object = self.panels()
        self._legend.object = self._legend_html()

    def panels(self) -> hv.Layout:
        """Build the panels from the current parameters.

        Returns:
            `hv.Layout` with one panel for each combination of row and
            column (those in `rows` and `columns`, or else those that have
            points), in rows of as many panels as there are columns. A
            panel is an overlay of one curve per group, titled
            `<row>, <column>`, and is empty for a combination without
            points. The layout is empty if there is no data.

        Raises:
            ValueError: If a named column is missing.
        """
        if self.data is None or self.data.empty:
            return hv.Layout([])
        self._check_columns()
        table = self.data.assign(
            **{
                name: self.data[name].astype(str)
                for name in (self.row, self.column, self.group)
            }
        )
        colors = dict(zip(*self._group_colors(table), strict=True))
        rows = self.rows or list(dict.fromkeys(table[self.row]))
        columns = self.columns or list(dict.fromkeys(table[self.column]))
        panels = []
        for row in rows:
            for column in columns:
                part = table[
                    (table[self.row] == row) & (table[self.column] == column)
                ]
                panel = self._panel(part, colors)
                panels.append(panel.relabel(f"{row}, {column}"))
        layout = hv.Layout(panels).cols(len(columns))
        return layout.opts(shared_axes=False)

    def _panel(self, part: pd.DataFrame, colors: dict) -> hv.Overlay:
        """Return the curves of one panel, one per group."""
        kdims = [hv.Dimension(self.x, label=self.xlabel or self.x)]
        vdims = [hv.Dimension(self.y, label=self.ylabel)]
        curves = [
            hv.Curve(
                group[[self.x, self.y]], kdims=kdims, vdims=vdims, label=name
            ).opts(
                color=colors[name],
                line_width=2,
                frame_width=self.width,
                frame_height=self.height,
                tools=["hover"],
                show_legend=False,
                axiswise=True,
                xticks=4,
                yticks=4,
            )
            for name, group in part.groupby(self.group, sort=False)
        ]
        if not curves:
            curves = [
                hv.Curve([], kdims=kdims, vdims=vdims).opts(
                    frame_width=self.width,
                    frame_height=self.height,
                    axiswise=True,
                )
            ]
        return hv.Overlay(curves)

    def _group_colors(self, table: pd.DataFrame) -> tuple[list, list]:
        names = list(dict.fromkeys(table[self.group]))
        text = {str(group): color for group, color in self.colors.items()}
        return names, series_colors(names, text)

    def _legend_html(self) -> str:
        """Return the legend of the groups as HTML, empty if no data."""
        if self.data is None or self.data.empty:
            return ""
        self._check_columns()
        table = self.data.assign(
            **{self.group: self.data[self.group].astype(str)}
        )
        names, colors = self._group_colors(table)
        items = "".join(
            f'<span style="margin-right:1.2em;white-space:nowrap">'
            f'<span style="display:inline-block;width:1.4em;height:0.3em;'
            f"background:{html.escape(css_color(color))};vertical-align:middle;"
            f'margin-right:0.4em"></span>{html.escape(name)}</span>'
            for name, color in zip(names, colors, strict=True)
        )
        return f"<div>{items}</div>"

    def _check_columns(self) -> None:
        wanted = [self.row, self.column, self.group, self.x, self.y]
        missing = [name for name in wanted if name not in self.data.columns]
        if missing:
            raise ValueError(f"DensityGrid data has no column {missing}")

    def __panel__(self) -> pn.Column:
        """Return the layout that Panel displays for this widget."""
        return self._layout
