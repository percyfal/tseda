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

from tseda import config
from tseda.compute import gnn_haplotypes, gnn_samples, windows_from_size
from tseda.selection import Highlight, link_highlight
from tseda.widgets import StackedArea, StackedBar

from .core import View
from .map import GeoMap

pn.extension(sizing_mode="stretch_both")


def individual_nodes(datastore) -> dict:
    """Return the nodes of each individual.

    Args:
        datastore: The application data store.

    Returns:
        dict: Individual id mapped to the list of its node ids.
    """
    inds = datastore.individuals_table.data.rx.value
    return {int(key): list(nodes) for key, nodes in inds.nodes.items()}


def populated_sample_sets(datastore) -> dict:
    """Return the selected sample sets that have samples.

    A sample set whose individuals have no nodes has nothing to plot.

    Args:
        datastore: The application data store.

    Returns:
        dict: Sample set id mapped to a non-empty list of sample node ids.
    """
    selected = datastore.individuals_table.sample_sets()
    return {key: nodes for key, nodes in selected.items() if nodes}


def sample_set_colors(datastore, sample_sets: dict) -> dict:
    """Return the colour of each sample set, keyed by sample set name.

    Colours are looked up by id: names are not guaranteed to be unique.

    Args:
        datastore: The application data store.
        sample_sets: Sample set id mapped to sample node ids.

    Returns:
        dict: Sample set name mapped to colour.
    """
    names = datastore.sample_sets_table.names
    table = datastore.sample_sets_table.data.rx.value
    return {names[key]: table.color[key] for key in sample_sets}


class GNNHaplotype(View):
    """Make GNN haplotype plot. This class creates a Panel object that displays
    a GNN haplotype plot for a selected individual.

    Attributes:
        individual_id (int): the ID of the individual to visualize (0-indexed).
        Defaults to None.
        window_size (int): The size of the window to use for visualization.
        Defaults to 10000. Must be greater than 0.
        warning_pane (pn.Alert): a warning panel that is displayed if no
        samples are selected.
        individual_id_warning (pn.Alert): a warning panel that is displayed
        if an invalid individual ID is entered.

    Methods:
        gnn(nodes, sample_sets) -> pd.DataFrame: gets the data for the plots.
        plots(nodes, sample_sets) -> list[StackedArea]: one plot per node.
        __panel__() -> pn.Column: Defines the layout of the main content area
        or sends out a warning message if the user input isn't valid.
        sidebar() -> pn.Card: Defines the layout of the sidebar content area.
    """

    individual_id = param.Integer(
        default=None,
        doc="Individual ID (0-indexed)",
    )

    window_size = param.Integer(
        default=10000, bounds=(1, None), doc="Size of window"
    )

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

    def gnn(self, nodes: list, sample_sets: dict) -> pd.DataFrame:
        """Creates the data for the haplotype GNN plots.

        Args:
            nodes (list): The sample node ids (haplotypes) of the individual.
            sample_sets (dict): Sample set id mapped to a non-empty list of
            sample node ids, as returned by `populated_sample_sets`.

        Returns:
            pd.DataFrame: One row per node and window, indexed by (node,
            start, end), with the GNN proportions of each sample set
            (labelled by name) as columns.
        """
        names = self.datastore.sample_sets_table.names
        ts = self.datastore.tsm.ts
        windows = windows_from_size(ts, self.window_size)
        df = gnn_haplotypes(ts, nodes, sample_sets, windows)
        df.columns = [names[key] for key in df.columns]
        return df

    def plots(self, nodes: list, sample_sets: dict) -> list[StackedArea]:
        """Creates one area plot per haplotype.

        Args:
            nodes (list): The sample node ids (haplotypes) of the individual.
            sample_sets (dict): Sample set id mapped to a non-empty list of
            sample node ids, as returned by `populated_sample_sets`.

        Returns:
            list[StackedArea]: The plot of each node, in the order of
            `nodes`.
        """
        data = self.gnn(nodes, sample_sets)
        colors = sample_set_colors(self.datastore, sample_sets)
        return [
            StackedArea(data=data.xs(node, level="node"), colors=colors)
            for node in nodes
        ]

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

    @pn.depends("individual_id", "window_size")
    def __panel__(self, **params) -> pn.Column:
        """Returns the main content for the GNN Haplotype plot which is
        retrieved from the `datastore.tsm.ts` attribute.

        Returns:
            pn.Column: One `StackedArea` per haplotype of the individual,
            or a warning message if the input isn't validated.
        """

        inds = self.datastore.individuals_table.data.rx.value
        nodes, info_column = self.check_inputs(inds)
        if nodes is None:
            return info_column
        sample_sets = populated_sample_sets(self.datastore)
        self.warning_pane.visible = len(sample_sets) == 0
        header = pn.pane.HTML(
            "<h2 style='margin: 0;'>"
            f"- Individual id {self.individual_id}</h2>",
            sizing_mode="stretch_width",
        )
        column = pn.Column(header, self.warning_pane)
        if not sample_sets:
            return column
        plots = self.plots(nodes, sample_sets)
        for i, (node, plot) in enumerate(zip(nodes, plots, strict=True)):
            column.append(
                pn.pane.Markdown(f"### Haplotype {i} (sample id {node})")
            )
            column.append(plot)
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
            self.param.window_size,
            self.individual_id_warning,
            collapsed=False,
            title="GNN haplotype options",
            header_background=config.SIDEBAR_BACKGROUND,
            active_header_background=config.SIDEBAR_BACKGROUND,
            styles=config.VCARD_STYLE,
        )


class VBar(View):
    """Make VBar plot of GNN output. This class creates a Panel object that
    displays a VBar plot of the sample sets.

    Attributes:
        sorting (pn.Selector): the selected population to base the sort order
        on.
        sort_order (pn.Selector): the selected sorting order
        (Ascending/Descending)
        highlight (Highlight): Optional model shared with other plots.
        The bars of the highlighted individuals are selected, and
        brushing bars sets it. Without it the plot is not linked.
        warning_pane (pn.Alert): a warning panel that is displayed if no
        samples are selected.

    Methods:
        gnn() -> pd.DataFrame: gets the data for the GNN VBar plot.
        __panel__() -> pn.panel: creates the panel containing the GNN VBar
        plot.
        sidebar() -> pn.Card: defines the layout of the sidebar content area
        for the VBar options.
    """

    sorting = param.Selector(
        doc="Select what population to base the sort order on. Default is "
        "to sort by sample index",
        allow_None=True,
        default=None,
        label="Sort by",
    )

    sort_order = param.Selector(
        doc="Select the sorting order.",
        objects=["Ascending", "Descending"],
        default="Ascending",
    )

    highlight = param.ClassSelector(
        class_=Highlight,
        default=None,
        doc="Highlighted individuals, shared with other plots.",
    )

    warning_pane = pn.pane.Alert(
        """Please select at least 1 sample to visualize this graph.
        Sample selection is done on the Individuals page.""",
        alert_type="warning",
    )

    def __init__(self, **params):
        super().__init__(**params)
        self._unlink = None

    def _unlink_plot(self) -> None:
        """Stop the plot that was shown last from reacting to `highlight`."""
        if self._unlink is not None:
            self._unlink()
            self._unlink = None

    def _link(self, widget: StackedBar) -> None:
        """Link the new plot to `highlight`, and unlink the old one."""
        self._unlink_plot()
        if self.highlight is not None:
            self._unlink = link_highlight(
                self.highlight,
                widget,
                Highlight.nodes,
                Highlight.set_nodes,
            )

    def populated_sample_sets(self) -> dict:
        """Returns the selected sample sets that have samples.

        A sample set whose individuals have no nodes has nothing to plot.
        The sort options are set to the sample sets returned, and a sort
        choice that is no longer among them is cleared.

        Returns:
            dict: Sample set id mapped to a list of sample node ids.
        """
        sample_sets = populated_sample_sets(self.datastore)
        names = self.datastore.sample_sets_table.names
        plotted = [names[key] for key in sample_sets]
        self.param.sorting.objects = [""] + plotted
        if self.sorting not in (None, "", *plotted):
            self.sorting = None
        return sample_sets

    def gnn(self, sample_sets: dict) -> pd.DataFrame:
        """Creates the data for the GNN VBar plot.

        Args:
            sample_sets (dict): Sample set id mapped to a non-empty list of
            sample node ids, as returned by `populated_sample_sets`.

        Returns:
            pd.DataFrame: One row per sample, indexed by (sample set
            name, sample node id), with the GNN proportions of each sample
            set (labelled by name) as columns.
        """
        names = self.datastore.sample_sets_table.names
        df = gnn_samples(self.datastore.tsm.ts, sample_sets)
        groups = [
            names[key] for key, nodes in sample_sets.items() for _ in nodes
        ]
        df.columns = [names[key] for key in df.columns]
        df.index = pd.MultiIndex.from_arrays(
            [groups, df.index], names=["sample set", "sample"]
        )
        return df

    def details(self, df: pd.DataFrame) -> pd.DataFrame:
        """Collects the individual of each sample for the hover tooltip.

        Args:
            df (pd.DataFrame): The table returned by `gnn`.

        Returns:
            pd.DataFrame: The individual id and name of each row of `df`.
        """
        inds = self.datastore.individuals_table.data.rx.value
        sample2ind = self.datastore.individuals_table.sample2ind
        individuals = [
            sample2ind[node] for node in df.index.get_level_values(1)
        ]
        return pd.DataFrame(
            {
                "individual": individuals,
                "name": inds.loc[individuals, "name"].tolist(),
            },
            index=df.index,
        )

    @pn.depends("sorting", "sort_order")
    def __panel__(self) -> Union[StackedBar, pn.pane.Alert]:
        """Returns the main content of the plot which is retrieved from the
        `datastore.tsm.ts` attribute by the gnn() function.

        Returns:
            pn.pane.Alert: a warning pane telling the user that it needs to
            select a sample.
            StackedBar: the GNN VBar plot.
        """
        sample_sets = self.populated_sample_sets()
        if len(sample_sets) < 1:
            self._unlink_plot()  # no plot is shown any more
            return self.warning_pane
        df = self.gnn(sample_sets)
        widget = StackedBar(
            data=df,
            details=self.details(df),
            colors=sample_set_colors(self.datastore, sample_sets),
            sort_by=self.sorting or None,
            sort_order=self.sort_order,
        )
        self._link(widget)
        return widget

    def sidebar(self):
        """Returns the content of the sidbar options for the VBar plot.

        Returns:
            pn.Card: The layout for the sidebar content area connected to the
            VBar plot.
        """
        # The sort direction has no effect until a sort column is chosen.
        sort_order = pn.widgets.Select.from_param(
            self.param.sort_order,
            disabled=pn.bind(lambda sorting: not sorting, self.param.sorting),
        )
        return pn.Card(
            self.param.sorting,
            sort_order,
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
        geomap (GeoMap): An instance of the GeoMap class, providing geographic
        visualizations of genomic data.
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
    geomap = param.ClassSelector(class_=GeoMap)
    vbar = param.ClassSelector(class_=VBar)
    gnnhaplotype = param.ClassSelector(class_=GNNHaplotype)

    def __init__(self, **params):
        super().__init__(**params)
        self.highlight = Highlight(
            individual_nodes=individual_nodes(self.datastore)
        )
        self.geomap = GeoMap(
            datastore=self.datastore, highlight=self.highlight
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

        return pn.Column(
            pn.Accordion(
                pn.Column(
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
                ),
                pn.Column(
                    self.vbar,
                    pn.pane.Markdown(
                        "**vBar** - Lorem ipsum",
                        sizing_mode="stretch_width",
                    ),
                    name="VBar Plot",
                ),
                pn.Column(
                    self.gnnhaplotype,
                    name="GNN Haplotype Plot",
                    sizing_mode="stretch_both",
                    min_height=600,
                ),
                active=[0, 1, 2],
            ),
            pn.Spacer(sizing_mode="stretch_both", max_height=5),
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
            self.geomap.sidebar,
            self.vbar.sidebar,
            self.gnnhaplotype.sidebar,
            self.sample_sets.sidebar_table,
        )
