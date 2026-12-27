"""Topologies page.

The page shows the weights of the unrooted topologies that relate four or
five sample sets along the genome (Martin and Van Belleghem, 2017).
"""

import panel as pn
import param

from tseda import config
from tseda.plots import TopologyWeightsPlot
from tseda.selection import drop_empty

from .core import FollowsSelection, View

pn.extension(sizing_mode="stretch_width")

REFERENCE = (
    "Martin SH, Van Belleghem SM (2017). Exploring evolutionary "
    "relationships across the genome using topology weighting. *Genetics* "
    "206(1):429-438. "
    "[doi:10.1534/genetics.116.194720]"
    "(https://doi.org/10.1534/genetics.116.194720)"
)


class TopologyWeights(FollowsSelection, View):
    """View of the topology weights of the selected sample sets.

    The plot itself, with its options, is in `tseda.plots` and knows
    nothing about the datastore. This page reads the current selection each
    time it is shown and gives it to the plot, and shows the options of the
    plot in the sidebar. The plot says by itself what to select when the
    number of sample sets is not four or five, so the view has no alert of
    its own and always shows the layout of the plot.

    Attributes:
        plot: The `TopologyWeightsPlot` of this view.
    """

    def __init__(self, **params):
        super().__init__(**params)
        self.plot = TopologyWeightsPlot(ts=self.datastore.tsm.ts)
        self._follow_selection()

    @property
    def tooltip(self) -> pn.widgets.TooltipIcon:
        """Return the tooltip of the view."""
        return pn.widgets.TooltipIcon(
            value=(
                "Weights of the unrooted topologies that relate 4 or 5 "
                "sample sets, along the genome. Select the sample sets "
                "on the Individuals page."
            )
        )

    def _update_plot(self) -> None:
        """Give the plot the current selection."""
        selection = self.datastore.selection
        # A sample set whose individuals have no nodes has nothing to plot.
        sample_sets = drop_empty(selection.sample_sets_of())
        self.plot.param.update(
            sample_sets=sample_sets,
            names=selection.names_of(sample_sets),
        )

    def __panel__(self) -> pn.Column:
        """Return the plot, drawn from the current selection."""
        self._update_plot()
        return self.plot.__panel__()

    def sidebar(self) -> pn.Card:
        """Return the options of the plot for the sidebar."""
        return pn.Card(
            self.plot.controls,
            collapsed=False,
            title="Topology weights options",
            header_background=config.SIDEBAR_BACKGROUND,
            active_header_background=config.SIDEBAR_BACKGROUND,
            styles=config.VCARD_STYLE,
        )


class TopologiesPage(View):
    """The "Topologies" page.

    Attributes:
        key: The unique key of the page ("topologies").
        title: The title of the page ("Topologies").
        weights: The view of the topology weights.
    """

    key = "topologies"
    title = "Topologies"
    weights = param.ClassSelector(class_=TopologyWeights)

    def __init__(self, **params):
        super().__init__(**params)
        self.weights = TopologyWeights(datastore=self.datastore)
        self.sample_sets = self.datastore.sample_sets_table

    def __panel__(self) -> pn.Column:
        """Return the main content of the page."""
        return pn.Column(
            pn.Accordion(
                pn.Column(
                    self.weights.tooltip,
                    self.weights,
                    name="Topology weights",
                ),
                active=[0],
            )
        )

    def sidebar(self) -> pn.Column:
        """Return the content of the sidebar."""
        return pn.Column(
            pn.pane.HTML(
                "<h2 style='margin: 0;'>Topologies</h2>",
                sizing_mode="stretch_width",
            ),
            pn.pane.Markdown(
                (
                    "This section shows the **weights of the unrooted "
                    "topologies** that relate 4 or 5 sample sets, along "
                    "the genome. Select the sample sets on the "
                    "Individuals page.\n\n" + REFERENCE
                ),
                sizing_mode="stretch_width",
            ),
            self.weights.sidebar(),
            self.sample_sets.sidebar_table,
        )
