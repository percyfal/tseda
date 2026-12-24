"""Map of the locations of individuals."""

import pandas as pd
import panel as pn
import param
import xyzservices.providers as xyz
from panel.viewable import Viewer

from tseda.compute import lonlat_to_mercator, mercator_extent
from tseda.widgets import SampleMap
from tseda.widgets.sample_map import WORLD_X, WORLD_Y

from ._base import HasControls

TILES = {
    "WorldImagery": xyz.Esri.WorldImagery,
    "WorldTopoMap": xyz.Esri.WorldTopoMap,
    "WorldStreetMap": xyz.Esri.WorldStreetMap,
    "WorldTerrain": xyz.Esri.WorldTerrain,
    "WorldShadedRelief": xyz.Esri.WorldShadedRelief,
    "WorldPhysical": xyz.Esri.WorldPhysical,
    "WorldGrayCanvas": xyz.Esri.WorldGrayCanvas,
}
"""The map tiles to choose from, by name."""


class MapPlot(HasControls, Viewer):
    """Plot the sampling locations of individuals on map tiles.

    Each row of `locations` is a point, for example an individual, with its
    longitude and latitude in degrees and optionally a colour. The plot
    converts the coordinates to the projection of the tiles and draws them
    with the `SampleMap` widget. Points with a missing location are not
    drawn. The map opens zoomed to the points, with some margin (the whole
    world if no point has a location, or if `zoom` is off). The map is
    interactive: brushing or tapping points sets
    `highlighted`, and assigning to `highlighted` selects those points.
    Link `highlighted` to other plots to select the same individuals
    everywhere.

    The plot is made once and updated: assign to a parameter (or use
    `param.update` for several at once) and it redraws, whether in code or
    with the widgets of `controls`. Assign new objects to `locations` and
    `details`; changing them in place does not redraw.

    Attributes:
        view: The `SampleMap` widget that draws the points.

    Examples:
        >>> import pandas as pd
        >>> locations = pd.DataFrame(
        ...     {"longitude": [10.0, 11.0], "latitude": [50.0, None]},
        ...     index=[7, 8],
        ... )
        >>> plot = MapPlot(locations=locations)
        >>> plot.points().index.tolist()
        [7, 8]
    """

    _watched = ("locations", "details", "tiles", "zoom", "height")

    height = param.Integer(
        default=600,
        bounds=(50, None),
        doc="Height in pixels of the map.",
    )
    locations = param.DataFrame(
        default=None,
        doc=(
            "One row per point, indexed by a unique key (for example the "
            "individual id), with the columns `longitude` and `latitude` "
            "in degrees and optionally `color`, the fill colour. A row "
            "without a location is not drawn. Nothing but the tiles is "
            "drawn without it."
        ),
    )
    details = param.DataFrame(
        default=None,
        doc=(
            "Optional extra columns shown when hovering over a point. "
            "Must have the same index as `locations`."
        ),
    )
    tiles = param.Selector(
        default="WorldPhysical",
        objects=list(TILES),
        doc="Select XYZ tiles for map",
    )
    zoom = param.Boolean(
        default=True,
        doc=(
            "Open the map zoomed to the points. If off, or if no point has "
            "a location, the map shows the whole world."
        ),
    )
    highlighted = param.List(
        default=[],
        doc=(
            "Keys (the index of `locations`) of the selected points. "
            "Two-way: brushing on the map sets it, and assigning to it "
            "selects those points."
        ),
    )

    def __init__(self, **params):
        """Create the plot and draw it."""
        super().__init__(**params)
        self.view = SampleMap(highlighted=list(self.highlighted))
        self.param.watch(self._update, list(self._watched))
        self.param.watch(self._to_view, "highlighted")
        self.view.param.watch(self._from_view, "highlighted")
        self._redraw()

    @property
    def controls(self) -> pn.Column:
        """The widgets of the options: the map tiles and the zoom."""
        return self._assemble(
            pn.Param(
                self,
                parameters=["tiles", "zoom"],
                show_name=False,
                margin=0,
                sizing_mode="stretch_width",
            )
        )

    def points(self) -> pd.DataFrame:
        """Convert the locations to the coordinates of the map tiles.

        Returns:
            One row per row of `locations`, with the same index, the Web
            Mercator coordinates `x` and `y` in metres (NaN for a point
            without a location) and `color` if `locations` has it.

        Raises:
            ValueError: If `locations` lacks the columns `longitude` or
                `latitude`.
        """
        if self.locations is None:
            return pd.DataFrame({"x": [], "y": []})
        locations: pd.DataFrame = self.locations
        missing = [
            column
            for column in ("longitude", "latitude")
            if column not in locations.columns
        ]
        if missing:
            raise ValueError(
                f"MapPlot locations need the columns longitude and "
                f"latitude: {missing}"
            )
        x, y = lonlat_to_mercator(locations.longitude, locations.latitude)
        points = pd.DataFrame({"x": x, "y": y}, index=locations.index)
        if "color" in locations.columns:
            points["color"] = locations["color"]
        return points

    def _redraw(self) -> None:
        points = self.points()
        details = None if self.locations is None else self.details
        x_range, y_range = self._ranges(points)
        self.view.param.update(
            data=points,
            details=details,
            tiles=TILES[self.tiles],
            height=self.height,
            x_range=x_range,
            y_range=y_range,
        )

    def _ranges(self, points: pd.DataFrame) -> tuple[tuple, tuple]:
        """Return the x and y range to open the map at."""
        extent = mercator_extent(points.x, points.y) if self.zoom else None
        return (WORLD_X, WORLD_Y) if extent is None else extent

    def _update(self, *events) -> None:
        """Redraw after a change; one call serves a batched update."""
        self._redraw()

    def _to_view(self, event) -> None:
        if list(event.new) != list(self.view.highlighted):
            self.view.highlighted = list(event.new)

    def _from_view(self, event) -> None:
        if list(event.new) != list(self.highlighted):
            self.highlighted = list(event.new)

    def __panel__(self) -> pn.pane.Bokeh:
        """Return the pane that Panel displays for this plot."""
        return self.view.__panel__()
