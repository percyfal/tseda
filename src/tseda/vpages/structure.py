"""Population structure page.

The page consists of a global GNN analysis, Fst for sample sets under
consideration, and a PCA of their samples. The GNN and Fst heatmaps order
the sample sets by clustering them and draw a dendrogram; the options of
the three plots are in the sidebar.

TODO:
- add parameter to subset sample sets of interest
"""

from typing import Union

import holoviews as hv
import panel as pn
import param

from tseda import config
from tseda.plots import FstPlot, GNNClusterPlot, PCAPlot
from tseda.selection import drop_empty

from .core import FollowsSelection, FollowsSelectionWithAlert, View

hv.extension("bokeh")
pn.extension(sizing_mode="stretch_width")


class _StructureView(FollowsSelectionWithAlert, View):
    """View of a structure plot: gives it the selection and shows it.

    The plot itself is in `tseda.plots` and knows nothing about the
    datastore. This page reads the current selection each time it is shown
    and gives it to the plot. While the page is shown it follows the
    selection: when a sample set is renamed, or individuals move between
    sets, in the table beside the plot, the plot is drawn again. The plots
    have no colours, so a new colour does not draw them. A page that is not
    shown waits until it is shown again.

    Attributes:
        plot: The plot of this page, made by `make_plot`.
        warning_pane (pn.pane.Alert): A warning message that is activated
        if less than two sample sets are selected.
    """

    own_widgets = ("warning_pane",)

    warning_pane = pn.pane.Alert(
        """Please select at least 2 samples to visualize this graph.
        Sample selection is done on the Individuals page.""",
        alert_type="warning",
    )

    def make_plot(self, ts):
        """Return the plot of this page for the tree sequence `ts`."""
        raise NotImplementedError

    def __init__(self, **params):
        super().__init__(**params)
        self.plot = self.make_plot(self.datastore.tsm.ts)
        self._follow_selection()

    def _update_plot(self) -> None:
        """Give the plot the current selection."""
        selection = self.datastore.selection
        # A sample set whose individuals have no nodes has nothing to plot.
        sample_sets = drop_empty(selection.sample_sets_of())
        self.plot.param.update(
            sample_sets=sample_sets, names=selection.names_of(sample_sets)
        )

    def _content(self) -> Union[pn.Column, pn.pane.Alert]:
        """Return the plot, or a warning if fewer than 2 sets have samples."""
        if len(self.plot.sample_sets) <= 1:
            return self.warning_pane
        return self.plot.__panel__()


class GNN(_StructureView):
    """View of the GNN cluster plot (`tseda.plots.GNNClusterPlot`)."""

    def make_plot(self, ts):
        """Return the GNN cluster plot for the tree sequence `ts`."""
        return GNNClusterPlot(ts=ts)


class Fst(_StructureView):
    """View of the Fst plot (`tseda.plots.FstPlot`)."""

    def make_plot(self, ts):
        """Return the Fst plot for the tree sequence `ts`."""
        return FstPlot(ts=ts)


class PCA(FollowsSelection, View):
    """View of the PCA plot (`tseda.plots.PCAPlot`).

    The plot itself is in `tseda.plots` and knows nothing about the
    datastore. This page reads the current selection each time it is shown
    and gives it, with the names and colours of the sample sets, to the
    plot. The plot says by itself if it has too few samples to draw.

    The page follows the selection while it is shown: when a sample set is
    renamed or recoloured, or individuals move between sets, in the table
    beside the plots, the plot is drawn again. A page that is not shown
    waits until it is shown again, so the PCA is not recomputed for
    nothing.

    Attributes:
        plot: The PCA plot of this page.
    """

    def __init__(self, **params):
        super().__init__(**params)
        self.plot = PCAPlot(ts=self.datastore.tsm.ts)
        self._follow_selection()

    def _update_plot(self) -> None:
        """Give the plot the current selection."""
        selection = self.datastore.selection
        # A sample set whose individuals have no nodes has nothing to plot.
        sample_sets = drop_empty(selection.sample_sets_of())
        self.plot.param.update(
            sample_sets=sample_sets,
            names=selection.names_of(sample_sets),
            colors=selection.colors_of(sample_sets),
        )

    def __panel__(self) -> pn.Column:
        """Returns the plot, drawn from the current selection."""
        self._update_plot()
        return self.plot.__panel__()


def _option_card(plot, title: str, collapsed: bool) -> pn.Card:
    """Return a sidebar card with the controls of a plot."""
    return pn.Card(
        plot.controls,
        collapsed=collapsed,
        title=title,
        header_background=config.SIDEBAR_BACKGROUND,
        active_header_background=config.SIDEBAR_BACKGROUND,
        styles=config.VCARD_STYLE,
    )


class StructurePage(View):
    """Represents the structure page of the tseda application.

    Attributes:
        key (str): A unique identifier for this view within the application.
        title (str): The title displayed on the page.
        gnn (param.ClassSelector): The gnn plot.
        fst (param.ClassSelector): The fst plot.
        pca (param.ClassSelector): The PCA plot.

    Methods:
        __panel__() -> pn.Column: Defines the layout of the main content area.
        sidebar() -> pn.Column: Defines the layout of the sidebar content area.
    """

    key = "structure"
    title = "Structure"
    gnn = param.ClassSelector(class_=GNN)
    fst = param.ClassSelector(class_=Fst)
    pca = param.ClassSelector(class_=PCA)

    def __init__(self, **params):
        super().__init__(**params)
        self.gnn = GNN(datastore=self.datastore)
        self.fst = Fst(datastore=self.datastore)
        self.pca = PCA(datastore=self.datastore)
        self.sample_sets = self.datastore.sample_sets_table

    def __panel__(self) -> pn.Column:
        """Returns the main content of the structure page.

        Returns:
            pn.Column: The layout for the main content area.
        """
        return pn.Column(
            pn.Accordion(
                pn.Column(self.gnn, name="GNN Cluster Plot"),
                pn.Column(self.fst, name="Fst"),
                pn.Column(self.pca, name="PCA"),
                active=[0, 1, 2],
            )
        )

    def sidebar(self) -> pn.Column:
        """Returns the content of the sidebar.

        Returns:
            pn.Column: The layout for the sidebar.
        """
        return pn.Column(
            pn.pane.HTML(
                "<h2 style='margin: 0;'>Structure</h2>",
                sizing_mode="stretch_width",
            ),
            pn.pane.Markdown(
                (
                    "This section provides an analysis of the **population "
                    "structure** based on genomic data. "
                    "You can explore three types of plots."
                ),
                sizing_mode="stretch_width",
            ),
            _option_card(self.gnn.plot, "GNN cluster plot options", False),
            _option_card(self.fst.plot, "Fst options", False),
            _option_card(self.pca.plot, "PCA options", True),
            self.sample_sets.sidebar_table,
        )
