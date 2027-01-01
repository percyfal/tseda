"""Module for creating a map of the world with sample locations.

The map is the `MapPlot` of `tseda.plots`. The page reads the located,
selected individuals and their colours from the datastore and gives them
to the plot. Given a `Highlight`, brushing on the map is linked to the
other plots that use it.
"""

import pandas as pd
import panel as pn

from tseda import config
from tseda.plots import MapPlot
from tseda.selection import Highlight, link_highlight

from .core import View

MAP_SECTION_HEIGHT = 720
"""Minimum height in pixels of the section that holds the map: the map
(`MapPlot.height`, 600) with room for the caption below it."""


class GeoMap(View):
    """Make the Geomap plot. This class creates a map that displays where
    the different samples were collected.

    The plot, with its options, is `MapPlot` (`tseda.plots`), which knows
    nothing about the datastore. The page gives it the selected
    individuals each time the individuals table changes.

    Attributes:
        plot (MapPlot): The map and its options.
        highlight (Highlight): Optional model shared with other plots.
        The map highlights its individuals and sets it when points are
        brushed. Without it the map is not linked.

    Methods:
        locations() -> pd.DataFrame: the selected individuals with their
        locations and colours.
        details(locations) -> pd.DataFrame: the hover details of the
        individuals.
        __panel__() -> MapPlot: Returns the map.
        sidebar() -> pn.Card: Defines the layout of the sidebar options for
        the Geomap.
    """

    def __init__(self, **params):
        super().__init__(**params)
        self.individuals_table = self.datastore.individuals_table
        self.plot = MapPlot()
        if self.highlight is not None:
            link_highlight(
                self.highlight,
                self.plot,
                lambda highlight: highlight.individuals,
                Highlight.set,
            )

    def _selected_individuals(self) -> pd.DataFrame:
        inds = self.datastore.selection.individuals
        return inds.loc[inds.selected]

    def locations(self) -> pd.DataFrame:
        """Collects the selected individuals for the map.

        Returns:
            pd.DataFrame: One row per selected individual, indexed by
            individual id, with the `longitude` and `latitude` (missing for
            an individual without a location) and the `color` of its sample
            set.
        """
        inds = self._selected_individuals()
        color = self.datastore.selection.individual_colors()
        return pd.DataFrame(
            {
                "longitude": inds.longitude,
                "latitude": inds.latitude,
                "color": color,
            },
            index=inds.index,
        )

    def details(self, locations: pd.DataFrame) -> pd.DataFrame:
        """Collects the hover details of the individuals on the map.

        Args:
            locations (pd.DataFrame): The table returned by `locations`.

        Returns:
            pd.DataFrame: The name, sample set (by name) and population of
            each row of `locations`.
        """
        details = self.datastore.selection.individual_details()
        return details.loc[locations.index]

    @pn.depends("individuals_table.version")
    def __panel__(self) -> MapPlot:
        """Returns the main content for the Geomap plot which is retrieved
        from the individuals table.

        Returns:
            MapPlot: the map, with one point per selected individual.
        """
        locations = self.locations()
        self.plot.param.update(
            locations=locations, details=self.details(locations)
        )
        return self.plot

    def sidebar(self):
        """Returns the content of the sidbar options for the Geomap plot.

        Returns:
            pn.Card: The layout for the sidebar content area connected to the
            Geomap plot.
        """
        return pn.Card(
            self.plot.controls,
            collapsed=True,
            title="Map options",
            header_background=config.SIDEBAR_BACKGROUND,
            active_header_background=config.SIDEBAR_BACKGROUND,
            styles=config.VCARD_STYLE,
        )
