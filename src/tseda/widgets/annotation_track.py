"""Annotation track widget: genes and regions along the genome."""

import pandas as pd
import panel as pn
import param
from bokeh.models import BasicTickFormatter, HoverTool, Range
from bokeh.plotting import figure as bokeh_figure
from panel.viewable import Viewer

REQUIRED = ("start", "end", "lane")
OPTIONAL = ("name", "strand", "note")


class _Annotations(param.DataFrame):
    """A data frame parameter that refuses tables that cannot be drawn.

    Checking when the value is set keeps the previous table if the new one
    is refused.
    """

    def _validate(self, val) -> None:
        super()._validate(val)
        if val is not None and len(val) > 0:
            check_annotations(val)


class AnnotationTrack(Viewer):
    """Draw genes and regions as boxes along the genome, one row per lane.

    Each row of `annotations` is a box from `start` to `end`, drawn in
    the row given by `lane` (lane 0 on top), so that overlapping features
    do not hide each other. Hovering over a box shows its name, position,
    strand and note. The widget only draws what it is given: it computes
    nothing (use `tseda.compute.assign_lanes` to get the lanes) and does
    not know about tree sequences or the datastore.

    Give the track the same `x_range` as a plot of a statistic along the
    genome to link their x axes.

    Assign a new object to `annotations` to update the plot; changing a
    DataFrame in place does not trigger a redraw. A table that cannot be
    drawn (a required column missing or with missing values, a feature
    that ends before it starts, lanes that are negative or not integers)
    is refused with a `ValueError` when it is assigned, and the previous
    table is kept.

    Examples:
        >>> table = pd.DataFrame(
        ...     {
        ...         "start": [0, 5],
        ...         "end": [10, 15],
        ...         "lane": [0, 1],
        ...         "name": ["a", "b"],
        ...     }
        ... )
        >>> track = AnnotationTrack(annotations=table)
        >>> track.figure().renderers[0].data_source.data["left"]
        [0, 5]
    """

    annotations = _Annotations(
        default=None,
        doc=(
            "The features, one per row: columns `start` and `end` (base "
            "pairs, like tskit positions) and `lane` (row of the track, "
            "from 0). The columns `name`, `strand` and `note` are shown "
            "on hover if present."
        ),
    )
    color = param.Color(default="#4c72b0", doc="Fill colour of the boxes.")
    lane_height = param.Integer(
        default=16, bounds=(4, None), doc="Height of one lane in pixels."
    )
    show_xaxis = param.Boolean(
        default=True,
        doc=(
            "Whether to show the x axis. Hide it when the track sits "
            "above a plot that has its own axis."
        ),
    )
    x_range = param.ClassSelector(
        class_=Range,
        default=None,
        doc=(
            "Bokeh range of the x axis. Give the same range to several "
            "widgets to link their x axes: zooming or panning one does the "
            "same in the others. By default the track has its own range, "
            "fitted to its data."
        ),
    )

    border_left = param.Integer(
        default=None,
        bounds=(0, None),
        allow_None=True,
        doc=(
            "Minimum space in pixels left of the plot area. Give the same "
            "value as to the plot below, so that the axes line up."
        ),
    )
    border_right = param.Integer(
        default=None,
        bounds=(0, None),
        allow_None=True,
        doc="Minimum space in pixels right of the plot area.",
    )

    legend_labels = param.List(
        default=[],
        item_type=str,
        doc=(
            "Labels of the legend of a plot below. The track draws an "
            "invisible legend with these labels to its right, which takes "
            "the same space as the legend of that plot, so that the plot "
            "areas of the two have the same width and the x axes line up."
        ),
    )

    def __init__(self, **params):
        """Create the widget and draw the initial plot."""
        super().__init__(**params)
        self._pane = pn.pane.Bokeh(sizing_mode="stretch_width")
        self._pane.object = self.figure()

    @param.depends(
        "annotations",
        "color",
        "lane_height",
        "show_xaxis",
        "x_range",
        "border_left",
        "border_right",
        "legend_labels",
        watch=True,
    )
    def _update(self) -> None:
        self._pane.object = self.figure()

    def figure(self) -> bokeh_figure:
        """Build the track from the current parameters.

        Returns:
            Bokeh figure with one box per row of `annotations`, or an
            empty figure (one lane, no boxes) if there are none.
        """
        table = self.annotations
        lanes = (
            1
            if table is None or len(table) == 0
            else (int(table["lane"].max()) + 1)
        )
        fig = self._empty_figure(lanes)
        if table is None or len(table) == 0:
            self._reserve_legend_space(fig)
            return fig
        source = self._source(table)
        boxes = fig.quad(
            left="left",
            right="right",
            bottom="bottom",
            top="top",
            source=source,
            fill_color=self.color,
            line_color=self.color,
            fill_alpha=0.6,
        )
        fig.add_tools(
            HoverTool(
                renderers=[boxes],
                tooltips=[
                    ("name", "@name"),
                    ("position", "@start{0,0} to @end{0,0}"),
                    ("strand", "@strand"),
                    ("note", "@note"),
                ],
            )
        )
        self._reserve_legend_space(fig)
        return fig

    def _reserve_legend_space(self, fig: bokeh_figure) -> None:
        """Add an invisible legend that takes the space of another one."""
        if not self.legend_labels:
            return
        for label in self.legend_labels:
            fig.line([], [], legend_label=label, line_alpha=0)
        legend = fig.legend[0]
        fig.add_layout(legend, "right")
        legend.label_text_alpha = 0
        legend.background_fill_alpha = 0
        legend.border_line_alpha = 0

    def _source(self, table: pd.DataFrame) -> dict:
        """Return the columns for the boxes, lane 0 drawn on top."""
        count = len(table)
        lane = table["lane"].to_numpy().astype("int64")
        source = {
            "left": table["start"].tolist(),
            "right": table["end"].tolist(),
            "start": table["start"].tolist(),
            "end": table["end"].tolist(),
            "bottom": (-lane - 0.85).tolist(),
            "top": (-lane - 0.15).tolist(),
        }
        for column in OPTIONAL:
            if column in table.columns:
                source[column] = table[column].fillna("").astype(str).tolist()
            else:
                source[column] = [""] * count
        return source

    def _empty_figure(self, lanes: int) -> bokeh_figure:
        range_options = (
            {} if self.x_range is None else {"x_range": self.x_range}
        )
        axis_height = 40 if self.show_xaxis else 0
        fig = bokeh_figure(
            **range_options,
            height=lanes * self.lane_height + 10 + axis_height,
            sizing_mode="stretch_width",
            tools="xpan,xwheel_zoom,reset",
            y_range=(-lanes, 0),
            toolbar_location="right",
        )
        if self.border_left is not None:
            fig.min_border_left = self.border_left
        if self.border_right is not None:
            fig.min_border_right = self.border_right
        fig.xaxis.formatter = BasicTickFormatter(use_scientific=False)
        fig.xaxis.visible = self.show_xaxis
        fig.yaxis.visible = False
        fig.grid.grid_line_color = None
        fig.outline_line_color = None
        fig.axis.major_label_text_font_size = "12pt"
        return fig

    def __panel__(self) -> pn.pane.Bokeh:
        """Return the pane that Panel displays for this widget."""
        return self._pane


def check_annotations(table: pd.DataFrame) -> None:
    """Check that a table can be drawn as a track.

    Args:
        table: Annotations with the columns `start`, `end` and `lane`.

    Raises:
        ValueError: If a required column is missing or has missing values,
            a feature ends before it starts, or the lanes are negative or
            not integers.
    """
    missing = [c for c in REQUIRED if c not in table.columns]
    if missing:
        raise ValueError(f"The annotations need the columns {missing}")
    incomplete = [c for c in REQUIRED if table[c].isna().any()]
    if incomplete:
        raise ValueError(f"The columns {incomplete} have missing values")
    if (table["end"] < table["start"]).any():
        raise ValueError("A feature ends before it starts")
    if not pd.api.types.is_integer_dtype(table["lane"]):
        raise ValueError("The lane numbers must be integers")
    if (table["lane"] < 0).any():
        raise ValueError("A lane number cannot be negative")
