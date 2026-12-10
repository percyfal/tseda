"""Genealogical Nearest Neighbors (GNN) analysis.

Draw GNN plots for individuals and haplotypes. The GNN plot shows the
GNN proportions in each sample set for each individual or haplotype.
The GNN proportions are calculated using the genealogical nearest
neighbors method.

Individuals are grouped and colored by sample set. The groupings and
colors can be modified in the sample set editor. Hovering over the bars
in the plot shows the GNN proportions of each sample set for a given
sample.

TODO:

- linked brushing between the map and the GNN plot
"""

from typing import Union

import holoviews as hv
import hvplot.pandas  # noqa
import pandas as pd
import panel as pn
import param

from tseda import config
from tseda.compute import gnn_samples
from tseda.widgets import StackedBar

from .core import View, make_windows
from .map import GeoMap

hv.extension("bokeh")
pn.extension(sizing_mode="stretch_both")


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
        plot(haplotype=0): makes the haplotype plot.
        plot_haplotype0(): calls the plot function for haplotype 0.
        plot_haplotype1(): calls the plot function for haplotype 1.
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

    def plot(
        self, haplotype: int = 0
    ) -> Union[hv.core.overlay.NdOverlay, pn.pane.Markdown]:
        """Creates the GNN Haplotype plot.

        Args:
            haplotype (int): Can be either 0 or 1 and will be used to plot
            haplotype 0 or haplotype 1.


        Returns:
            pn.pane.Markdown: A message directed to the user to enter a valid
            correct sample ID.
            pn.pane.Markdown: A placeholder pane in place to show the
            warningmessage when a incorrect sample ID is entered.
            hv.core.overlay.NdOverlay: A GNN Haplotype plot.
        """

        if self.individual_id is None:
            return pn.pane.Markdown("Enter a sample ID")
        if self.window_size is not None:
            windows = make_windows(
                self.window_size, self.datastore.tsm.ts.sequence_length
            )
        else:
            windows = None
        data = self.datastore.haplotype_gnn(
            self.individual_id, windows=windows
        )
        df = data.loc[data.index.get_level_values("haplotype") == haplotype]
        df = df.droplevel(["haplotype", "end"])
        if list(df.columns) == []:
            self.warning_pane.visible = True
            return pn.pane.Markdown("")
        else:
            self.warning_pane.visible = False
        populations = [str(x) for x in df.columns]
        colormap = [
            self.datastore.sample_sets_table.color_by_name[x]
            for x in df.columns
        ]
        df.reset_index(inplace=True)
        # TODO: hvplot ignores tools/default_tools parameter
        p = df.hvplot.area(
            x="start",
            y=populations,
            color=colormap,
            legend="right",
            fill_alpha=0.5,
            min_height=300,
            responsive=True,
            tools=[
                "pan",
                "xpan",
                "xwheel_zoom",
                "box_select",
                "save",
                "reset",
            ],
        )
        p.opts(
            default_tools=[
                "pan",
                "xpan",
                "xwheel_zoom",
                "box_select",
                "save",
                "reset",
            ],
            active_tools=[
                "pan",
                "xpan",
                "xwheel_zoom",
                "box_select",
                "save",
                "reset",
            ],
            tools=["xpan", "xwheel_zoom", "box_select", "save", "reset"],
            ylabel="Proportion",
        )
        return p

    def plot_haplotype0(
        self,
    ) -> Union[hv.core.overlay.NdOverlay, pn.pane.Markdown]:
        """Creates the GNN Haplotype plot for haplotype 0.

        Returns:
            pn.pane.Markdown: A message directed to the user to enter a valid
            correct sample ID.
            pn.pane.Markdown: A placeholder pane in place to show the
            warningmessage when a incorrect sample ID is entered.
            hv.core.overlay.NdOverlay: A GNN Haplotype plot for haplotype 0.
        """
        return self.plot(0)

    def plot_haplotype1(
        self,
    ) -> Union[hv.core.overlay.NdOverlay, pn.pane.Markdown]:
        """Creates the GNN Haplotype plot for haplotype 1.

        Returns:
            pn.pane.Markdown: A message directed to the user to enter a valid
            correct sample ID.
            pn.pane.Markdown: A placeholder pane in place to show the
            warningmessage when a incorrect sample ID is entered.
            hv.core.overlay.NdOverlay: A GNN Haplotype plot for haplotype 1.
        """
        return self.plot(1)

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
            pn.Column: The layout for the main content area of the GNN
            Haplotype plot or a warning message if the input isn't validated.
        """

        inds = self.datastore.individuals_table.data.rx.value
        nodes = self.check_inputs(inds)
        if nodes[0] is not None:
            return pn.Column(
                pn.pane.HTML(
                    "<h2 style='margin: 0;'>"
                    f"- Individual id {self.individual_id}</h2>",
                    sizing_mode="stretch_width",
                ),
                self.warning_pane,
                pn.pane.Markdown(f"### Haplotype 0 (sample id {nodes[0][0]})"),
                self.plot_haplotype0,
                pn.pane.Markdown(f"### Haplotype 1 (sample id {nodes[0][1]})"),
                self.plot_haplotype1,
            )
        else:
            return nodes[1]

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

    warning_pane = pn.pane.Alert(
        """Please select at least 1 sample to visualize this graph.
        Sample selection is done on the Individuals page.""",
        alert_type="warning",
    )

    def populated_sample_sets(self) -> dict:
        """Returns the selected sample sets that have samples.

        A sample set whose individuals have no nodes has nothing to plot.
        The sort options are set to the sample sets returned, and a sort
        choice that is no longer among them is cleared.

        Returns:
            dict: Sample set id mapped to a list of sample node ids.
        """
        selected = self.datastore.individuals_table.sample_sets()
        sample_sets = {k: nodes for k, nodes in selected.items() if nodes}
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
            return self.warning_pane
        df = self.gnn(sample_sets)
        # Look colours up by id: names are not guaranteed to be unique.
        names = self.datastore.sample_sets_table.names
        table = self.datastore.sample_sets_table.data.rx.value
        colors = {names[key]: table.color[key] for key in sample_sets}
        return StackedBar(
            data=df,
            details=self.details(df),
            colors=colors,
            sort_by=self.sorting or None,
            sort_order=self.sort_order,
        )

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
        self.geomap = GeoMap(datastore=self.datastore)
        self.vbar = VBar(datastore=self.datastore)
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
