"""Map widget showing sample locations on map tiles."""

from collections.abc import Hashable

import numpy as np
import pandas as pd
import panel as pn
import param
from bokeh.models import ColumnDataSource, HoverTool
from bokeh.plotting import figure as bokeh_figure
from panel.viewable import Viewer

from ._options import HasHeight

WORLD_X = (-20037508.34, 20037508.34)
"""x range, in Web Mercator metres, of the whole world."""

WORLD_Y = (-8399737.89, 11068715.66)
"""y range of the default view: latitudes -60 to 70 degrees."""


class SampleMap(HasHeight, Viewer):
    """Plot points on a map, with a two-way selection.

    Each row of `data` is a point, for example an individual. The points
    are given in Web Mercator metres (the projection of the usual map
    tiles), so the widget needs no geographic libraries; see
    `tseda.compute.lonlat_to_mercator` to convert from longitude and
    latitude. The widget only draws what it is given: it computes nothing
    and does not know about tree sequences or the datastore.

    `highlighted` lists the keys (the index of `data`) of the selected
    points. It is two-way: brushing or tapping on the map sets it, and
    assigning to it from outside selects those points. Keys that are not
    on the map (for example individuals without a location) are kept in
    `highlighted` but not drawn.

    Assign a new object to `data`, `details` or `highlighted` to update
    the plot; changing them in place does not trigger a redraw.

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame(
        ...     {"x": [0.0, 1e6], "y": [0.0, 2e6]}, index=[10, 11]
        ... )
        >>> widget = SampleMap(data=df, highlighted=[11])
        >>> widget.figure().renderers[0].data_source.data["key"]
        ['10', '11']
        >>> widget.figure().renderers[0].data_source.selected.indices
        [1]
    """

    data = param.DataFrame(
        default=None,
        doc=(
            "Points to plot. The index holds a unique key per point; the "
            "columns `x` and `y` are Web Mercator coordinates in metres, "
            "and the optional column `color` the fill colour. Rows with a "
            "missing coordinate are not drawn."
        ),
    )
    details = param.DataFrame(
        default=None,
        doc=(
            "Optional extra columns shown in the hover tooltip. Must "
            "have the same index as `data`."
        ),
    )
    highlighted = param.List(
        default=[],
        doc="Keys of the selected points (two-way, see the class doc).",
    )
    tiles = param.Parameter(
        default=None,
        doc=(
            "Map tiles: an `xyzservices` provider, a tile URL or the name "
            "of a Bokeh tile provider. None draws no tiles."
        ),
    )
    tile_alpha = param.Number(
        default=0.5, bounds=(0, 1), doc="Opacity of the tiles"
    )
    size = param.Integer(default=12, bounds=(1, None), doc="Point size")
    x_range = param.Tuple(default=WORLD_X, length=2, doc="x range (metres)")
    y_range = param.Tuple(default=WORLD_Y, length=2, doc="y range (metres)")
    height = param.Integer(default=600)

    def __init__(self, **params):
        """Create the widget and draw the initial plot."""
        super().__init__(**params)
        self._source: ColumnDataSource | None = None
        self._keys: list[Hashable] = []
        self._pane = pn.pane.Bokeh(sizing_mode="stretch_width")
        self._redraw()

    @param.depends(
        "data",
        "details",
        "tiles",
        "tile_alpha",
        "size",
        "x_range",
        "y_range",
        "height",
        watch=True,
    )
    def _update(self) -> None:
        self._redraw()

    def _redraw(self) -> None:
        """Show a new figure, and keep its selection in step."""
        fig, source, keys = self._build()
        if self._source is not None:
            # The old selection counts positions in the old row order.
            self._source.selected.remove_on_change(
                "indices", self._on_selection
            )
        self._keys = keys
        self._source = source
        source.selected.on_change("indices", self._on_selection)
        self._pane.object = fig

    @param.depends("highlighted", watch=True)
    def _apply_highlighted(self) -> None:
        """Select the points whose keys are in `highlighted`."""
        if self._source is None:
            return
        wanted = self._positions()
        if set(self._source.selected.indices) != set(wanted):
            self._source.selected.indices = wanted

    def _positions(self, keys: list[Hashable] | None = None) -> list[int]:
        """Return the row positions of the highlighted keys on the map."""
        highlighted = set(self.highlighted)
        keys = self._keys if keys is None else keys
        return [i for i, key in enumerate(keys) if key in highlighted]

    def _on_selection(self, attr: str, old: list, new: list) -> None:
        """Set `highlighted` after the user selects points on the map."""
        keys = [self._keys[i] for i in new]
        if set(keys) == {self._keys[i] for i in self._positions()}:
            return  # echo of `highlighted`, or nothing changed
        self.highlighted = keys

    def figure(self) -> bokeh_figure:
        """Build a plot from the current parameters.

        This is a snapshot, drawn with the current `highlighted`
        selection but not kept in step with it. The widget itself shows
        its own figure, which is.

        Returns:
            Bokeh figure with the tiles and one point per row of `data`
            that has both coordinates, or just the tiles if there is no
            data.

        Raises:
            ValueError: If `data` lacks the columns `x` and `y` or has
                duplicate keys, or if `details` has a different index from
                `data`.
        """
        return self._build()[0]

    def _build(self) -> tuple[bokeh_figure, ColumnDataSource, list[Hashable]]:
        """Build a figure, its data source and the keys of the points."""
        frame = self._valid_rows()
        keys = list(frame.index)
        source = ColumnDataSource(self._source_data(frame))
        source.selected.indices = self._positions(keys)
        fig = self._empty_figure()
        if len(frame) > 0:
            self._add_points(fig, source, "color" in frame.columns)
        return fig, source, keys

    def _valid_rows(self) -> pd.DataFrame:
        """Return the rows of `data` that can be drawn."""
        _check_details(self.data, self.details)
        if self.data is None or self.data.empty:
            return pd.DataFrame({"x": [], "y": []})
        _check_data(self.data)
        data: pd.DataFrame = self.data
        # `pd.NA` in an object column needs an explicit NaN to convert.
        x = data["x"].to_numpy(dtype=float, na_value=np.nan)
        y = data["y"].to_numpy(dtype=float, na_value=np.nan)
        frame = data.assign(x=x, y=y)
        return frame.loc[np.isfinite(x) & np.isfinite(y)]

    def _source_data(self, frame: pd.DataFrame) -> dict[str, list]:
        """Collect the columns of the Bokeh data source.

        The hover details use the generated names `d0`, `d1`, ..., so
        labels in the data can be anything without clashing.
        """
        columns = {
            "x": frame["x"].tolist(),
            "y": frame["y"].tolist(),
            "key": [str(key) for key in frame.index],
        }
        if "color" in frame.columns:
            columns["color"] = frame["color"].tolist()
        if self.details is not None and len(frame) > 0:
            details = self.details.loc[frame.index]
            for i in range(details.shape[1]):
                columns[f"d{i}"] = details.iloc[:, i].tolist()
        return columns

    def _empty_figure(self) -> bokeh_figure:
        fig = bokeh_figure(
            x_range=self.x_range,
            y_range=self.y_range,
            x_axis_type="mercator",
            y_axis_type="mercator",
            height=self.height,
            sizing_mode="stretch_width",
            tools="pan,wheel_zoom,box_select,tap,reset,save",
            active_scroll="wheel_zoom",
        )
        if self.tiles is not None:
            fig.add_tile(self.tiles, alpha=self.tile_alpha)
        return fig

    def _add_points(
        self, fig: bokeh_figure, source: ColumnDataSource, has_color: bool
    ) -> None:
        renderer = fig.scatter(
            "x",
            "y",
            source=source,
            size=self.size,
            fill_color="color" if has_color else "steelblue",
            fill_alpha=0.7,
            line_color="black",
            nonselection_alpha=0.2,
        )
        tooltips = [("id", "@key")]
        if self.details is not None:
            tooltips += [
                (str(column), f"@d{i}")
                for i, column in enumerate(self.details.columns)
            ]
        fig.add_tools(HoverTool(renderers=[renderer], tooltips=tooltips))

    def __panel__(self) -> pn.pane.Bokeh:
        """Return the pane that Panel displays for this widget."""
        return self._pane


def _check_data(data: pd.DataFrame) -> None:
    """Check the columns and index of non-empty `data`."""
    missing = [c for c in ("x", "y") if c not in data.columns]
    if missing:
        raise ValueError(
            f"SampleMap data needs the columns x and y: {missing}"
        )
    if not data.index.is_unique:
        raise ValueError("SampleMap data needs a unique index (the keys)")


def _check_details(
    data: pd.DataFrame | None, details: pd.DataFrame | None
) -> None:
    """Check that `details` is indexed like `data`, when both are given."""
    if data is None or details is None:
        return
    if not details.index.equals(data.index):
        raise ValueError("details must have the same index as data")
