"""Module for creating a map of the world with sample locations.

Draw the individuals on map tiles, using the `SampleMap` widget. The
map is interactive and can be drawn using different XYZ tiles. Given a
`Highlight`, brushing on the map is linked to the other plots that use
it.
"""

import pandas as pd
import panel as pn
import param
import xyzservices.providers as xyz

from tseda import config
from tseda.compute import lonlat_to_mercator
from tseda.selection import Highlight, link_highlight
from tseda.widgets import SampleMap

from .core import View

tiles_options = {
    "WorldImagery": xyz.Esri.WorldImagery,
    "WorldTopoMap": xyz.Esri.WorldTopoMap,
    "WorldStreetMap": xyz.Esri.WorldStreetMap,
    "WorldTerrain": xyz.Esri.WorldTerrain,
    "WorldShadedRelief": xyz.Esri.WorldShadedRelief,
    "WorldPhysical": xyz.Esri.WorldPhysical,
    "WorldGrayCanvas": xyz.Esri.WorldGrayCanvas,
}


class GeoMap(View):
    """Make the Geomap plot. This class creates a map that displays where
    the different samples were collected.

    Attributes:
        tiles_selector (pn.Selector): the selected tiles for the map
        visualisation.
        highlight (Highlight): Optional model shared with other plots.
        The map highlights its individuals and sets it when points are
        brushed. Without it the map is not linked.

    Methods:
        points() -> pd.DataFrame: the located, selected individuals.
        details(points) -> pd.DataFrame: the hover details of the points.
        __panel__() -> SampleMap: Returns the map.
        sidebar() -> pn.Card: Defines the layout of the sidebar options for
        the Geomap.
    """

    tiles_selector = param.Selector(
        default="WorldPhysical",
        objects=list(tiles_options.keys()),
        doc="Select XYZ tiles for map",
    )

    highlight = param.ClassSelector(
        class_=Highlight,
        default=None,
        doc="Highlighted individuals, shared with other plots.",
    )

    def __init__(self, **params):
        super().__init__(**params)
        self.individuals_table = self.datastore.individuals_table
        self._unlink = None

    def _link(self, widget: SampleMap) -> None:
        """Link the new map to `highlight`, and unlink the old one."""
        if self._unlink is not None:
            self._unlink()
            self._unlink = None
        if self.highlight is not None:
            self._unlink = link_highlight(
                self.highlight,
                widget,
                lambda highlight: highlight.individuals,
                Highlight.set,
            )

    def _selected_individuals(self) -> pd.DataFrame:
        inds = self.datastore.individuals_table.data.rx.value
        return inds.loc[inds.selected]

    def points(self) -> pd.DataFrame:
        """Collects the selected individuals for the map.

        Returns:
            pd.DataFrame: One row per selected individual, indexed by
            individual id, with the Web Mercator coordinates `x` and `y`
            (NaN for an individual without a location) and the `color` of
            its sample set.
        """
        inds = self._selected_individuals()
        x, y = lonlat_to_mercator(inds.longitude, inds.latitude)
        color = self.datastore.color.loc[inds.index]
        return pd.DataFrame({"x": x, "y": y, "color": color}, index=inds.index)

    def details(self, points: pd.DataFrame) -> pd.DataFrame:
        """Collects the hover details of the individuals on the map.

        Args:
            points (pd.DataFrame): The table returned by `points`.

        Returns:
            pd.DataFrame: The name, population and sample set id of each
            row of `points`.
        """
        inds = self.datastore.individuals_table.data.rx.value
        return inds.loc[points.index, ["name", "population", "sample_set_id"]]

    @pn.depends("individuals_table.refresh_button.value", "tiles_selector")
    def __panel__(self) -> SampleMap:
        """Returns the main content for the Geomap plot which is retrieved
        from the individuals table.

        Returns:
            SampleMap: the map, with one point per selected individual.
        """
        points = self.points()
        widget = SampleMap(
            data=points,
            details=self.details(points),
            tiles=tiles_options[self.tiles_selector],
        )
        self._link(widget)
        return widget

    def sidebar(self):
        """Returns the content of the sidbar options for the Geomap plot.

        Returns:
            pn.Card: The layout for the sidebar content area connected to the
            Geomap plot.
        """
        return pn.Card(
            self.param.tiles_selector,
            collapsed=True,
            title="Map options",
            header_background=config.SIDEBAR_BACKGROUND,
            active_header_background=config.SIDEBAR_BACKGROUND,
            styles=config.VCARD_STYLE,
        )
