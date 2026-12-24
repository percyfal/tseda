"""Stacked bar widget."""

from collections.abc import Hashable

import pandas as pd
import panel as pn
import param
from bokeh.models import ColumnDataSource, FactorRange, HoverTool
from bokeh.plotting import figure as bokeh_figure
from panel.viewable import Viewer

from ._helpers import (
    LEGEND_POSITIONS,
    check_unique_text,
    place_legend,
    series_colors,
)

SORT_ORDERS = ["Ascending", "Descending"]


class StackedBar(Viewer):
    """Plot proportions as stacked bars, grouped along the x axis.

    Each row of `data` is one bar and each column one stacked segment. The
    rows are collected in labelled groups (for example the samples of a
    sample set, one group per set). The widget only draws what it is
    given: it computes nothing and does not know about tree sequences or
    the datastore.

    `highlighted` lists the labels (the second index level) of the
    selected bars. It is two-way: brushing on the plot sets it, and
    assigning to it from outside selects those bars. Bars in different
    groups that share a label are selected together. Labels without a bar
    are kept in `highlighted` but not drawn.

    Assign a new object to `data`, `details`, `colors` or `highlighted` to
    update the plot; changing them in place does not trigger a redraw. Set
    `data` before `sort_by`: the sort options are the columns of `data`.

    Examples:
        >>> import pandas as pd
        >>> index = pd.MultiIndex.from_tuples(
        ...     [("A", "s1"), ("A", "s2"), ("B", "s3")]
        ... )
        >>> df = pd.DataFrame(
        ...     {"x": [0.2, 0.9, 0.5], "y": [0.8, 0.1, 0.5]}, index=index
        ... )
        >>> widget = StackedBar(data=df, sort_by="x")
        >>> list(widget.figure().x_range.factors)
        [('A', 's1'), ('A', 's2'), ('B', 's3')]
        >>> widget.highlighted = ["s3"]
        >>> widget.figure().renderers[0].data_source.selected.indices
        [2]
    """

    data = param.DataFrame(
        default=None,
        doc=(
            "Values to plot. Rows are bars, indexed by a two-level "
            "(group, bar label) MultiIndex; columns are the stacked "
            "segments. Groups appear in the order of first occurrence."
        ),
    )
    details = param.DataFrame(
        default=None,
        doc=(
            "Optional extra columns shown in the hover tooltip. Must "
            "have the same index as `data`."
        ),
    )
    colors = param.Dict(
        default={},
        doc=(
            "Colour of each column of `data`, keyed by column label. "
            "Columns without an entry get a colour from a default palette."
        ),
    )
    highlighted = param.List(
        default=[],
        doc="Labels of the selected bars (two-way, see the class doc).",
    )
    sort_by = param.Selector(
        default=None,
        objects=[None],
        allow_None=True,
        label="Sort by",
        doc=(
            "Column to sort the bars by within each group, or None to "
            "keep the order of `data`. The sorted column is stacked at "
            "the bottom. The options follow the columns of `data`."
        ),
    )
    sort_order = param.Selector(
        default="Ascending", objects=SORT_ORDERS, doc="Direction of sorting"
    )
    ylabel = param.String(default="Proportion", doc="y axis label")
    title = param.String(default="", doc="Plot title")
    legend_position = param.Selector(
        default="right",
        objects=LEGEND_POSITIONS,
        doc="Where to place the legend.",
    )
    height = param.Integer(default=400, bounds=(50, None), doc="Plot height")

    def __init__(self, **params):
        """Create the widget and draw the initial plot."""
        # The options of `sort_by` come from `data`, so set it last.
        sort_by = params.pop("sort_by", None)
        super().__init__(**params)
        self._source: ColumnDataSource | None = None
        self._labels: list[Hashable] = []
        self._pane = pn.pane.Bokeh(sizing_mode="stretch_width")
        self._sync_sort_options()
        # The figure is built once below, not by the `_update` watcher.
        with param.parameterized.discard_events(self):
            self.sort_by = sort_by
        self._redraw()

    @param.depends(
        "data",
        "details",
        "colors",
        "sort_by",
        "sort_order",
        "ylabel",
        "title",
        "legend_position",
        "height",
        watch=True,
    )
    def _update(self) -> None:
        self._sync_sort_options()
        self._redraw()

    def _redraw(self) -> None:
        """Show a new figure, and keep its selection in step."""
        fig, source, labels = self._build()
        if self._source is not None:
            # The old selection counts positions in the old bar order.
            self._source.selected.remove_on_change(
                "indices", self._on_selection
            )
        self._labels = labels
        self._source = source
        source.selected.on_change("indices", self._on_selection)
        self._pane.object = fig

    @param.depends("highlighted", watch=True)
    def _apply_highlighted(self) -> None:
        """Select the bars whose labels are in `highlighted`."""
        if self._source is None:
            return
        wanted = self._positions()
        if set(self._source.selected.indices) != set(wanted):
            self._source.selected.indices = wanted

    def _positions(self, labels: list[Hashable] | None = None) -> list[int]:
        """Return the bar positions of the highlighted labels."""
        highlighted = set(self.highlighted)
        labels = self._labels if labels is None else labels
        return [i for i, label in enumerate(labels) if label in highlighted]

    def _on_selection(self, attr: str, old: list, new: list) -> None:
        """Set `highlighted` after the user selects bars."""
        labels = list(dict.fromkeys(self._labels[i] for i in new))
        shown = {self._labels[i] for i in self._positions()}
        if set(labels) == shown:
            # An echo of `highlighted`, or a brush that keeps its labels.
            # Bars that share a label are selected together: restore any
            # the brush left out.
            self._apply_highlighted()
            return
        self.highlighted = labels

    def _sync_sort_options(self) -> None:
        """Offer the columns of `data` as sort keys.

        A `sort_by` that is no longer a column is reset to None.
        """
        columns = [] if self.data is None else list(self.data.columns)
        self.param.sort_by.objects = [None, *columns]
        if self.sort_by not in self.param.sort_by.objects:
            self.sort_by = None

    def figure(self) -> bokeh_figure:
        """Build a plot from the current parameters.

        This is a snapshot, drawn with the current `highlighted`
        selection but not kept in step with it. The widget itself shows
        its own figure, which is.

        Returns:
            Bokeh figure with one stacked bar per row of `data`, or an
            empty figure (axes only) if there is no data.

        Raises:
            ValueError: If `data` does not have a two-level index, if two
                columns or two bars have the same label once converted to
                text, or if `details` has a different index from `data`.
        """
        return self._build()[0]

    def _build(self) -> tuple[bokeh_figure, ColumnDataSource, list[Hashable]]:
        """Build a figure, its data source and the label of each bar."""
        frame = self._ordered_data()
        columns = list(frame.columns)
        series = {f"s{i}": column for i, column in enumerate(columns)}
        source = ColumnDataSource(self._source_data(frame, series))
        labels = [label for _, label in frame.index]
        source.selected.indices = self._positions(labels)
        fig = self._empty_figure(list(source.data["x"]))
        if series:
            self._add_bars(fig, source, series)
            self._add_hover(fig, series)
        return fig, source, labels

    def _ordered_data(self) -> pd.DataFrame:
        """Return `data` checked, sorted and with the sort column first."""
        _check_details(self.data, self.details)
        if self.data is not None:
            check_unique_text(
                [str(c) for c in self.data.columns], "StackedBar", "column"
            )
        if self.data is None or self.data.size == 0:
            return pd.DataFrame(
                index=pd.MultiIndex.from_arrays([[], []]), columns=[]
            )
        _check_data(self.data)
        frame: pd.DataFrame = self.data
        if self.sort_by is None or self.sort_by not in frame.columns:
            return frame
        frame = _sort_within_groups(
            frame, self.sort_by, ascending=self.sort_order == "Ascending"
        )
        others = [c for c in frame.columns if c != self.sort_by]
        return frame.loc[:, [self.sort_by, *others]]

    def _source_data(
        self, frame: pd.DataFrame, series: dict[str, Hashable]
    ) -> dict[str, list]:
        """Collect the columns of the Bokeh data source.

        The segment values use the generated names `s0`, `s1`, ..., and
        the hover details `d0`, `d1`, ..., so labels in the data can be
        anything without clashing.
        """
        index = frame.index
        columns = {
            "x": [(str(group), str(label)) for group, label in index],
            "group": [str(group) for group, _ in index],
            "label": [str(label) for _, label in index],
        }
        for name, column in series.items():
            columns[name] = frame[column].tolist()
        if self.details is not None:
            details = self.details.loc[index]
            for i in range(details.shape[1]):
                columns[f"d{i}"] = details.iloc[:, i].tolist()
        return columns

    def _empty_figure(self, factors: list[tuple[str, str]]) -> bokeh_figure:
        fig = bokeh_figure(
            x_range=FactorRange(
                *factors, group_padding=0.1, subgroup_padding=0
            ),
            height=self.height,
            sizing_mode="stretch_width",
            tools="xpan,xwheel_zoom,box_select,save,reset",
            y_axis_label=self.ylabel,
            title=self.title or None,
        )
        fig.axis.major_tick_line_color = None
        fig.axis.minor_tick_line_color = None
        fig.axis.axis_line_color = None
        fig.grid.grid_line_color = None
        fig.outline_line_color = "black"
        fig.xaxis.group_label_orientation = 1.0
        fig.xaxis.subgroup_label_orientation = 1.0
        fig.xaxis.group_text_font_size = "14pt"
        fig.xaxis.major_label_orientation = 1.0
        fig.xaxis.major_label_text_font_size = "0pt"
        fig.xaxis.separator_line_width = 2.0
        fig.xaxis.separator_line_color = "grey"
        fig.xaxis.separator_line_alpha = 0.5
        fig.yaxis.major_label_text_font_size = "12pt"
        fig.yaxis.axis_label_text_font_size = "14pt"
        return fig

    def _add_bars(
        self,
        fig: bokeh_figure,
        source: ColumnDataSource,
        series: dict[str, Hashable],
    ) -> None:
        colors = series_colors(list(series.values()), self.colors)
        fig.vbar_stack(
            list(series),
            source=source,
            x="x",
            color=colors,
            legend_label=[str(column) for column in series.values()],
            width=1,
            line_color="black",
            line_alpha=0.7,
            line_width=0.5,
            fill_alpha=0.5,
        )
        place_legend(fig, self.legend_position)

    def _add_hover(
        self, fig: bokeh_figure, series: dict[str, Hashable]
    ) -> None:
        tooltips = [("group", "@group"), ("bar", "@label")]
        if self.details is not None:
            tooltips += [
                (str(column), f"@d{i}")
                for i, column in enumerate(self.details.columns)
            ]
        tooltips += [
            (str(column), f"@{name}{{0.00}}")
            for name, column in series.items()
        ]
        fig.add_tools(HoverTool(tooltips=tooltips))

    def __panel__(self) -> pn.pane.Bokeh:
        """Return the pane that Panel displays for this widget."""
        return self._pane


def _check_data(data: pd.DataFrame) -> None:
    """Check the index of non-empty `data`."""
    if data.index.nlevels != 2:
        raise ValueError(
            "StackedBar data needs a two-level (group, bar label) index; "
            f"got {data.index.nlevels} level(s)"
        )
    check_unique_text(
        [(str(group), str(label)) for group, label in data.index],
        "StackedBar",
        "bar",
    )


def _check_details(
    data: pd.DataFrame | None, details: pd.DataFrame | None
) -> None:
    """Check that `details` is indexed like `data`, when both are given."""
    if data is None or details is None:
        return
    if not details.index.equals(data.index):
        raise ValueError("details must have the same index as data")


def _sort_within_groups(
    data: pd.DataFrame, column: Hashable, ascending: bool
) -> pd.DataFrame:
    """Sort the rows by `column` inside each group; keep the group order."""
    # Rank the groups by the text Bokeh shows, so that groups 1 and "1",
    # which share one label, also share one rank.
    shown = [str(group) for group in data.index.get_level_values(0)]
    group_rank = pd.factorize(pd.Series(shown))[0]
    order = (
        pd.DataFrame({"group": group_rank, "value": data[column].to_numpy()})
        .sort_values(
            ["group", "value"], ascending=[True, ascending], kind="stable"
        )
        .index
    )
    return data.iloc[order]
