"""Genealogical Nearest Neighbors (GNN) analysis.

Draw GNN plots for individuals and haplotypes. The GNN plot shows the
GNN proportions in each sample set for each individual or haplotype.
The GNN proportions are calculated using the genealogical nearest
neighbors method.

Individuals are grouped and colored by sample set. The groupings and
colors can be modified in the sample set editor. Hovering over the bars
in the plot shows the GNN proportions of each sample set for a given
sample.

The map and the bar plot are linked: brushing individuals on the map
highlights their samples in the bar plot, and brushing bars highlights
the individuals they belong to on the map.
"""

from typing import Union

import pandas as pd
import panel as pn
import param

from tseda import config, selection
from tseda.plots import GNNBarPlot, GNNHaplotypePlot
from tseda.selection import Highlight, individual_nodes, link_highlight

from .core import FollowsSelection, View
from .map import GeoMap

pn.extension(sizing_mode="stretch_both")


def populated_sample_sets(datastore) -> dict:
    """Return the selected sample sets that have samples.

    A sample set whose individuals have no nodes has nothing to plot.

    Args:
        datastore: The application data store.

    Returns:
        dict: Sample set id mapped to a non-empty list of sample node ids.
    """
    return selection.drop_empty(datastore.selection.sample_sets_of())


class GNNHaplotype(FollowsSelection, View):
    """View of the GNN haplotype plot of one individual.

    The plot itself, with its options, is `GNNHaplotypePlot`
    (`tseda.plots`), which knows nothing about the datastore. This page
    reads the individual and the current selection, gives the nodes of the
    individual and the sample sets to the plot, and shows the options of
    the plot in the sidebar. The plot shows the selection as it was when
    the page was last drawn (see `tseda.selection_model`: pages do not watch
    the selection); draw the page again after changing the selection.

    Attributes:
        individual_id (int): the ID of the individual to visualize (0-indexed).
        Defaults to None.
        plot: The `GNNHaplotypePlot` of this page.
        warning_pane (pn.Alert): a warning panel that is displayed if no
        samples are selected.
        individual_id_warning (pn.Alert): a warning panel that is displayed
        if an invalid individual ID is entered.
    """

    individual_id = param.Integer(
        default=None,
        doc="Individual ID (0-indexed)",
    )

    own_widgets = ("warning_pane", "individual_id_warning")

    warning_pane = pn.pane.Alert(
        """Please select at least 1 sample to visualize these graphs.
        Sample selection is done on the Individuals page.""",
        alert_type="warning",
        visible=False,
    )

    individual_id_warning = pn.pane.Alert(
        "",
        alert_type="warning",
        visible=False,
    )

    def __init__(self, **params):
        super().__init__(**params)
        self.plot = GNNHaplotypePlot(ts=self.datastore.tsm.ts)
        self._follow_selection()

    def _selection_params(self) -> dict:
        """Return the current selection as the options of the plot.

        Shows the warning if no sample set has samples.
        """
        selection = self.datastore.selection
        sample_sets = populated_sample_sets(self.datastore)
        self.warning_pane.visible = len(sample_sets) == 0
        return {
            "sample_sets": sample_sets,
            "names": selection.names_of(sample_sets),
            "colors": selection.colors_of(sample_sets),
        }

    def _update_plot(self) -> None:
        """Give the plot the current selection."""
        self.plot.param.update(**self._selection_params())

    def check_inputs(self, inds: pd.core.frame.DataFrame) -> tuple:
        """Checks the inputs to the GNN Haplotype plot.

        Args:
            inds (pandas.core.frame.DataFrame): Contains the data in the
            individuals table.

        Returns:
            pn.pane.Column: If the input argument is valid this column will
            return the nodes of the index and an empty Column. Otherwise it
            will return a None value and a Column telling the user to enter a
            valid sample ID.
        """
        max_id = inds.index.max()
        info_column = pn.Column(
            pn.pane.Markdown(
                "**Enter a valid sample id to see the GNN haplotype plot.**"
            ),
        )
        if self.individual_id is None:
            self.individual_id_warning.visible = False  # No warning for None
            return None, info_column

        try:
            if (
                not isinstance(self.individual_id, (int, float))
                or self.individual_id < 0
            ):
                self.individual_id_warning.object = (
                    "The individual ID does not exist. "
                    f"Valid IDs are in the range 0-{max_id}."
                )
                self.individual_id_warning.visible = True
                return (None, info_column)
            else:
                self.individual_id_warning.visible = False
                nodes = inds.loc[self.individual_id].nodes
                info_column = pn.Column(pn.pane.Markdown(""))
                return (nodes, info_column)
        except KeyError:
            self.individual_id_warning.object = (
                "The individual ID does not exist. "
                f"Valid IDs are in the range 0-{max_id}."
            )
            self.individual_id_warning.visible = True
            return (None, info_column)

    @pn.depends("individual_id")
    def __panel__(self) -> pn.Column:
        """Returns the plot of the individual, drawn from the selection.

        Returns:
            pn.Column: The plot of the haplotypes of the individual, or a
            warning message if the input isn't validated. A new window
            size or axis link changes the plot itself.
        """

        nodes, info_column = self.check_inputs(
            self.datastore.selection.individuals
        )
        if nodes is None:
            return info_column
        selection_params = self._selection_params()
        header = pn.pane.HTML(
            "<h2 style='margin: 0;'>"
            f"- Individual id {self.individual_id}</h2>",
            sizing_mode="stretch_width",
        )
        column = pn.Column(header, self.warning_pane)
        if not selection_params["sample_sets"]:
            return column
        self.plot.param.update(
            nodes=[int(node) for node in nodes], **selection_params
        )
        column.append(self.plot)
        return column

    def sidebar(self) -> pn.Card:
        """Returns the content of the sidbar options for the GNN Haplotype
        plot.

        Returns:
            pn.Card: The layout for the sidebar content area connected to the
            GNN Haplotype plot.
        """
        return pn.Card(
            self.param.individual_id,
            self.plot.controls,
            self.individual_id_warning,
            collapsed=False,
            title="GNN haplotype options",
            header_background=config.SIDEBAR_BACKGROUND,
            active_header_background=config.SIDEBAR_BACKGROUND,
            styles=config.VCARD_STYLE,
        )


class VBar(FollowsSelection, View):
    """View of the GNN bar plot of the selected samples.

    The plot itself, with its sort options, is `GNNBarPlot`
    (`tseda.plots`), which knows nothing about the datastore or the
    selection. This page reads the current selection each time it is shown
    and gives it to the plot, shows the options of the plot in the sidebar,
    and links the bars of the plot to `highlight`. While the page is shown
    it follows the selection: when a sample set is renamed or recoloured,
    or individuals move between sets, in the table beside the plot, the
    plot is drawn again. A page that is not shown waits until it is shown
    again.

    Attributes:
        plot: The `GNNBarPlot` of this page.
        highlight (Highlight): Optional model shared with other plots.
        The bars of the highlighted individuals are selected, and
        brushing bars sets it. Without it the plot is not linked.
        warning_pane (pn.Alert): a warning panel that is displayed if no
        samples are selected.
    """

    own_widgets = ("warning_pane",)

    warning_pane = pn.pane.Alert(
        """Please select at least 1 sample to visualize this graph.
        Sample selection is done on the Individuals page.""",
        alert_type="warning",
    )

    def __init__(self, **params):
        super().__init__(**params)
        self._unlink = None
        self.plot = GNNBarPlot(ts=self.datastore.tsm.ts)
        # The plot makes a new bar widget at each redraw: link each one.
        self.plot.param.watch(self._link, "bars")
        self.param.watch(self._link, "highlight")
        self._link()
        self._follow_selection()

    def _unlink_plot(self) -> None:
        """Stop the plot that was shown last from reacting to `highlight`."""
        if self._unlink is not None:
            self._unlink()
            self._unlink = None

    def _link(self, *events) -> None:
        """Link the plot shown to `highlight`, and unlink the old one."""
        self._unlink_plot()
        if self.highlight is not None and self.plot.bars is not None:
            self._unlink = link_highlight(
                self.highlight,
                self.plot.bars,
                Highlight.nodes,
                Highlight.set_nodes,
            )

    def _update_plot(self) -> None:
        """Give the plot the current selection."""
        selection = self.datastore.selection
        sample_sets = populated_sample_sets(self.datastore)
        self.plot.param.update(
            sample_sets=sample_sets,
            names=selection.names_of(sample_sets),
            colors=selection.colors_of(sample_sets),
            individual_names=self.individual_names(),
        )

    def __panel__(self) -> Union[pn.Column, pn.pane.Alert]:
        """Returns the plot, drawn from the current selection.

        Returns:
            pn.pane.Alert: a warning pane telling the user that it needs to
            select a sample.
            pn.Column: the GNN bar plot.
        """
        self._update_plot()
        if len(self.plot.sample_sets) < 1:
            return self.warning_pane
        return self.plot.__panel__()

    def individual_names(self) -> dict:
        """Returns the name of each individual, for the hover tooltip."""
        details = self.datastore.selection.individual_details()
        return details["name"].to_dict()

    def sidebar(self):
        """Returns the content of the sidbar options for the VBar plot.

        Returns:
            pn.Card: The layout for the sidebar content area connected to the
            VBar plot.
        """
        return pn.Card(
            self.plot.controls,
            collapsed=False,
            title="GNN VBar options",
            header_background=config.SIDEBAR_BACKGROUND,
            active_header_background=config.SIDEBAR_BACKGROUND,
            styles=config.VCARD_STYLE,
        )


class IGNNPage(View):
    """Make the iGNN page. This class creates the iGNN page.

    Attributes:
        key (str): A unique identifier for the iGNN instance.
        title (str): The display title for the iGNN instance.
        geomap (GeoMap | None): An instance of the GeoMap class, providing
        geographic visualizations of genomic data; `None` if `show_map` is
        False.
        vbar (VBar): An instance of the VBar class, providing bar plot
        visualizations of genomic data.
        gnnhaplotype (GNNHaplotype): An instance of the GNNHaplotype class,
        handling GNN-based haplotype analysis.
        sample_sets (pandas.DataFrame): A DataFrame containing information
        about the available sample sets.

    Methods:
        __panel__() -> pn.Column: Defines the layout of the main content area.
        sidebar() -> pn.Column: Defines the layout of the sidebar content area.
    """

    key = "iGNN"
    title = "iGNN"
    geomap = param.ClassSelector(class_=GeoMap, allow_None=True)
    vbar = param.ClassSelector(class_=VBar)
    gnnhaplotype = param.ClassSelector(class_=GNNHaplotype)

    def __init__(self, **params):
        super().__init__(**params)
        if self.highlight is None:  # the app gives every page one
            inds = self.datastore.selection.individuals
            self.highlight = Highlight(individual_nodes=individual_nodes(inds))
        self.geomap = (
            GeoMap(datastore=self.datastore, highlight=self.highlight)
            if self.show_map
            else None
        )
        self.vbar = VBar(datastore=self.datastore, highlight=self.highlight)
        self.gnnhaplotype = GNNHaplotype(datastore=self.datastore)
        self.sample_sets = self.datastore.sample_sets_table

    def __panel__(self) -> pn.Column:
        """Returns the main content of the page which is retrieved from the
        `datastore.tsm.ts` attribute.

        Returns:
            pn.Column: The layout for the main content area.
        """

        sections = [
            pn.Column(
                self.vbar,
                name="VBar Plot",
            ),
            pn.Column(
                self.gnnhaplotype,
                name="GNN Haplotype Plot",
                sizing_mode="stretch_both",
                min_height=600,
            ),
        ]
        if self.geomap is not None:
            sections.insert(0, self._map_section())
        return pn.Column(
            pn.Accordion(*sections, active=list(range(len(sections)))),
            pn.Spacer(sizing_mode="stretch_both", max_height=5),
        )

    def _map_section(self) -> pn.Column:
        """Return the section with the map and its caption."""
        return pn.Column(
            pn.Column(self.geomap, sizing_mode="scale_both"),
            pn.pane.Markdown(
                "**Map** - Displays the geographical locations "
                "where samples were collected and visually "
                "represents their group sample affiliations "
                "through colors.",
                sizing_mode="stretch_both",
            ),
            name="Geomap",
            min_width=400,
            min_height=600,
            sizing_mode="stretch_both",
        )

    def sidebar(self) -> pn.Column:
        """Returns the sidebar content of the page which is retrieved from the
        `datastore.tsm.ts` attribute.

        Returns:
           pn.Column: The layout for the sidebar content area.
        """

        return pn.Column(
            pn.pane.HTML(
                "<h2 style='margin: 0;'>iGNN</h2>", sizing_mode="stretch_width"
            ),
            pn.pane.Markdown(
                (
                    "This section provides interactive visualizations for "
                    "**Genealogical Nearest Neighbors "
                    "(GNN)** analysis.<br><br>"
                    "Use the controls below to customize the plots and "
                    "adjust parameters."
                ),
                sizing_mode="stretch_width",
            ),
            *([self.geomap.sidebar] if self.geomap is not None else []),
            self.vbar.sidebar,
            self.gnnhaplotype.sidebar,
            self.sample_sets.sidebar_table,
        )
