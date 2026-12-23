"""Population genetic statistics.

TODO:
- add more stats
- add xwheel zoom and pan
"""

import holoviews as hv
import panel as pn
import param
from bokeh.models import Range1d

from tseda import config
from tseda.plots import DensityPlot, MultiwayStatsPlot, OnewayStatsPlot

from .core import FollowsSelection, View

hv.extension("bokeh")
pn.extension(sizing_mode="stretch_width")


class OnewayStats(FollowsSelection, View):
    """View of the one-way population genetic statistics plot.

    The plot itself, with its options, is `OnewayStatsPlot`
    (`tseda.plots`), which knows nothing about the datastore. This page
    reads the current selection each time it is shown and gives it to the
    plot, and shows the options of the plot in the sidebar.

    Attributes:
        plot: The `OnewayStatsPlot` of this page.
        sample_select_warning: Alert shown when no sample set is selected.
    """

    own_widgets = ("sample_select_warning",)

    sample_select_warning = pn.pane.Alert(
        """Select at least 1 sample set to see this plot.
        Sample sets are selected on the Individuals page""",
        alert_type="warning",
    )

    @property
    def tooltip(self):
        """Returns a TooltipIcon widget containing information about the oneway
        statistical plot and how to edit it.

        Returns:
            pn.widgets.TooltipIcon: A TooltipIcon widget displaying
            the information.
        """
        return pn.widgets.TooltipIcon(
            value=(
                "Oneway statistical plot. The colors can be modified "
                "in the sample set editor page."
            )
        )

    def __init__(self, **params):
        super().__init__(**params)
        self.plot = OnewayStatsPlot(
            ts=self.datastore.tsm.ts, annotations=self.datastore.annotations
        )
        self._follow_selection()

    def _update_plot(self) -> None:
        """Give the plot the current selection."""
        selection = self.datastore.selection
        sample_sets = selection.sample_sets_of()
        self.plot.param.update(
            sample_sets=sample_sets,
            names=selection.names_of(sample_sets),
            colors=selection.color_by_name(),
        )

    def __panel__(self) -> pn.Column | pn.pane.Alert:
        """Returns the plot, drawn from the current selection.

        Returns:
            The layout of the plot, or an alert if no sample set is
            selected.
        """
        if len(self.datastore.selection.sample_sets_of()) < 1:
            return self.sample_select_warning
        self._update_plot()
        return self.plot.__panel__()

    def sidebar(self) -> pn.Card:
        """Returns the content of the sidebar.

        Returns:
            pn.Card: The layout for the sidebar.
        """
        return pn.Card(
            self.plot.controls,
            collapsed=False,
            title="Oneway statistics plotting options",
            header_background=config.SIDEBAR_BACKGROUND,
            active_header_background=config.SIDEBAR_BACKGROUND,
            styles=config.VCARD_STYLE,
        )


class MultiwayStats(FollowsSelection, View):
    """View of the multiway population genetic statistics plot.

    The plot itself, with its options and the choice of pairs, is
    `MultiwayStatsPlot` (`tseda.plots`), which knows nothing about the
    datastore. This page reads the current selection each time it is shown
    and gives it to the plot, and shows the options of the plot in the
    sidebar.

    Attributes:
        plot: The `MultiwayStatsPlot` of this page.
        sample_select_warning: Alert shown when fewer than two sample sets
            are selected.
    """

    own_widgets = ("sample_select_warning",)

    sample_select_warning = pn.pane.Alert(
        """Select at least 2 sample sets to see this plot.
        Sample sets are selected on the Individuals page""",
        alert_type="warning",
    )

    def __init__(self, **params):
        super().__init__(**params)
        self.plot = MultiwayStatsPlot(
            ts=self.datastore.tsm.ts, annotations=self.datastore.annotations
        )
        self._follow_selection()

    def _update_plot(self) -> None:
        """Give the plot the current selection."""
        selection = self.datastore.selection
        sample_sets = selection.sample_sets_of()
        self.plot.param.update(
            sample_sets=sample_sets,
            names=selection.names_of(sample_sets),
        )

    @property
    def tooltip(self):
        """Returns a TooltipIcon widget containing information about the
        multiway statistical plot and how to edit it.

        Returns:
            pn.widgets.TooltipIcon: A TooltipIcon widget displaying
            the information.
        """
        return pn.widgets.TooltipIcon(
            value=(
                "Multiway statistical plot. The colors can be modified "
                "in the colormap dropdown list."
            )
        )

    def __panel__(self) -> pn.Column | pn.pane.Alert:
        """Returns the plot, drawn from the current selection.

        The plot always gets the selection, so that the pairs it offers
        follow the selected sample sets.

        Returns:
            The layout of the plot, or an alert if fewer than two sample
            sets are selected.
        """
        self._update_plot()
        if len(self.plot.sample_sets) < 2:
            return self.sample_select_warning
        return self.plot.__panel__()

    def sidebar(self) -> pn.Card:
        """Returns the content of the sidebar.

        Returns:
            pn.Card: The layout for the sidebar.
        """
        return pn.Card(
            self.plot.controls,
            collapsed=False,
            title="Multiway statistics plotting options",
            header_background=config.SIDEBAR_BACKGROUND,
            active_header_background=config.SIDEBAR_BACKGROUND,
            styles=config.VCARD_STYLE,
        )


class DensityStats(FollowsSelection, View):
    """View of the density plot of the window values of a statistic.

    The plot itself, with its options, is `DensityPlot` (`tseda.plots`),
    which knows nothing about the datastore. This page reads the current
    selection each time it is shown and gives it to the plot, and shows
    the options of the plot in the sidebar.

    Attributes:
        plot: The `DensityPlot` of this page.
        sample_select_warning: Alert shown when no sample set is selected.
    """

    own_widgets = ("sample_select_warning",)

    sample_select_warning = pn.pane.Alert(
        """Select at least 1 sample set to see this plot.
        Sample sets are selected on the Individuals page""",
        alert_type="warning",
    )

    @property
    def tooltip(self):
        """Returns a TooltipIcon widget containing information about the
        density plot.

        Returns:
            pn.widgets.TooltipIcon: A TooltipIcon widget displaying
            the information.
        """
        return pn.widgets.TooltipIcon(
            value=(
                "Density plot of the window values of a statistic, by mode "
                "and window size. The colors can be modified in the sample "
                "set editor page."
            )
        )

    def __init__(self, **params):
        super().__init__(**params)
        self.plot = DensityPlot(ts=self.datastore.tsm.ts)
        self._follow_selection()

    def _update_plot(self) -> None:
        """Give the plot the current selection."""
        selection = self.datastore.selection
        sample_sets = selection.sample_sets_of()
        self.plot.param.update(
            sample_sets=sample_sets,
            names=selection.names_of(sample_sets),
            colors=selection.color_by_name(),
        )

    def __panel__(self) -> pn.Column | pn.pane.Alert:
        """Returns the plot, drawn from the current selection.

        Returns:
            The layout of the plot, or an alert if no sample set is
            selected.
        """
        if len(self.datastore.selection.sample_sets_of()) < 1:
            return self.sample_select_warning
        self._update_plot()
        return self.plot.__panel__()

    def sidebar(self) -> pn.Card:
        """Returns the content of the sidebar.

        Returns:
            pn.Card: The layout for the sidebar.
        """
        return pn.Card(
            self.plot.controls,
            collapsed=False,
            title="Density plotting options",
            header_background=config.SIDEBAR_BACKGROUND,
            active_header_background=config.SIDEBAR_BACKGROUND,
            styles=config.VCARD_STYLE,
        )


class StatsPage(View):
    """This class defines a view for the "Statistics" page.

    Attributes:
    key (str):
        The unique key for the page (default: "stats").
    title (str):
        The title of the page (default: "Statistics").
    oneway (param.ClassSelector):
        A parameter to select the OnewayStats class for one-way plots.
    multiway (param.ClassSelector):
        A parameter to select the MultiwayStats class for multi-way plots.
    density (param.ClassSelector):
        A parameter to select the DensityStats class for density plots.
    sample_sets (SampleSetsTable):  # Assuming SampleSetsTable exists elsewhere
        The SampleSetsTable object for managing sample set information.

    Methods:
    __panel__() -> pn.Column:
        Generates the panel for the "Statistics" page with one-way,
        multi-way and density plot accordions.
    sidebar() -> pn.Card:
        Creates the sidebar panel for the "Statistics"
    """

    key = "stats"
    title = "Statistics"
    oneway = param.ClassSelector(class_=OnewayStats)
    multiway = param.ClassSelector(class_=MultiwayStats)
    density = param.ClassSelector(class_=DensityStats)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.oneway = OnewayStats(datastore=self.datastore)
        self.multiway = MultiwayStats(datastore=self.datastore)
        self.density = DensityStats(datastore=self.datastore)
        # One x range for both plots, so that zooming or panning the genome
        # in one does the same in the other.
        shared = Range1d(start=0, end=self.datastore.tsm.ts.sequence_length)
        self.oneway.plot.x_range = shared
        self.multiway.plot.x_range = shared
        self.sample_sets = self.datastore.sample_sets_table

    def __panel__(self):
        """Returns the main content of the page.

        Returns:
            pn.Column: The layout for the main content area.
        """
        return pn.Column(
            pn.Accordion(
                pn.Column(
                    self.oneway.tooltip,
                    self.oneway,
                    name="Oneway Statistics Plot",
                ),
                pn.Column(
                    self.multiway.tooltip,
                    self.multiway,
                    name="Multiway Statistics Plot",
                ),
                pn.Column(
                    self.density.tooltip,
                    self.density,
                    name="Density Plot",
                ),
                active=[0, 1, 2],
            ),
        )

    def sidebar(self):
        """Returns the content of the sidebar.

        Returns:
            pn.Card: The layout for the sidebar.
        """
        return pn.Column(
            pn.pane.HTML(
                "<h2 style='margin: 0;'>Statistics</h2>",
                sizing_mode="stretch_width",
            ),
            pn.pane.Markdown(
                (
                    "This section provides **population genetic "
                    "statistics** to analyze genetic variation "
                    "and divergence among sample sets.<br><br>"
                    "Use the controls below to customize the plots and "
                    "adjust parameters."
                ),
                sizing_mode="stretch_width",
            ),
            self.oneway.sidebar,
            self.multiway.sidebar,
            self.density.sidebar,
            self.sample_sets.sidebar_table,
        )
