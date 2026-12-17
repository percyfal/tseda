"""Population genetic statistics.

TODO:
- add more stats
- add generic stats class and let oneway and multiway inherit from it
- add xwheel zoom and pan
- catch error / alert when using mode="branch" on uncalibrated trees
"""

import holoviews as hv
import panel as pn
import param
from holoviews.plotting.util import process_cmap

from tseda import config
from tseda.compute import (
    outlier_windows,
    sample_set_pairs,
    windowed_pairwise_stat,
    windows_from_size,
)
from tseda.plots import OnewayStatsPlot
from tseda.plots.stats import curves_and_boxplots, outlier_note

from .core import View

hv.extension("bokeh")
pn.extension(sizing_mode="stretch_width")


MULTIWAY_FIG_TEXT = {
    "Fst": "**Multiway Fst plot** - Lorem Ipsum",
    "divergence": "**Multiway divergence plot** - Lorem Ipsum",
}


class OutlierMarking(View):
    """Base class of the statistics plots that can mark outlier windows."""

    mark_outliers = param.Boolean(
        default=False,
        doc="Mark windows in the tails of the distribution with a star.",
    )
    outlier_tail = param.Number(
        label="Outlier tail (%)",
        default=2.5,
        bounds=(0.1, 10),
        step=0.1,
        doc="Percent of the windows in each tail that are marked.",
    )

    def outliers_of(self, data):
        """Return the windows to mark in `data`, or `None` if off."""
        if not self.mark_outliers:
            return None
        return outlier_windows(data, tail=self.outlier_tail / 100)

    def outlier_notes(self) -> list:
        """Return the explanation of the stars, or nothing if off."""
        if not self.mark_outliers:
            return []
        return [outlier_note(self.outlier_tail)]


class OnewayStats(View):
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
        self.plot = OnewayStatsPlot(ts=self.datastore.tsm.ts)

    def __panel__(self) -> pn.Column | pn.pane.Alert:
        """Returns the plot, drawn from the current selection.

        Returns:
            The layout of the plot, or an alert if no sample set is
            selected.
        """
        selection = self.datastore.selection
        sample_sets = selection.sample_sets_of()
        if len(sample_sets) < 1:
            return self.sample_select_warning
        self.plot.param.update(
            sample_sets=sample_sets,
            names=selection.names_of(sample_sets),
            colors=selection.color_by_name(),
        )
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


class MultiwayStats(OutlierMarking):
    """This class defines a view for multi-way population genetic statistics
    plots.

    Attributes:
    mode (param.Selector):
        A parameter to select the calculation mode ("site" or "branch").
        Branch mode is only available for calibrated data. (default: "site")
    statistic (param.Selector):
        A parameter to select the statistic to calculate (e.g., "Fst",
        "divergence").
        Names correspond to tskit method names. (default: "Fst")
    window_size (param.Integer):
        A parameter to define the size of the window for window-based
        statistics.
        (default: 10000, bounds=(1, None))
    comparisons (pn.widgets.MultiChoice):
        A multi-choice widget for selecting sample set pairs to compare.
        Each page object has its own (see `View.own_widgets`).
    sample_select_warning (pn.pane.Alert):
        An alert panel displayed when no sample sets are selected. Each
        page object has its own.
    cmaps (dict):
        A dictionary containing available Holoviews colormaps.
    colormap (param.Selector):
        A parameter to select the colormap for the plot.
        (default: "glasbey_dark")

    Methods:
    set_multichoice_options():
        Updates the options for the comparisons multi-choice widget based
        on available sample sets. It runs each time the plot is drawn,
        because the options follow the current selection and the page is
        drawn each time it is shown.
    __panel__() -> pn.Column:
        Generates the view containing the multiway statistics plot.
        Raises a warning if no sample sets are selected.
    sidebar() -> pn.Card:
        Creates the sidebar panel with controls for the plot.
    """

    mode = param.Selector(
        objects=["site"],
        default="site",
        doc="""Select mode (site or branch) for statistics.
        Branch mode is only available for calibrated data.""",
    )
    statistic = param.Selector(
        objects=["Fst", "divergence"],
        default="Fst",
        doc="Select statistic. Names correspond to tskit method names.",
    )
    window_size = param.Integer(
        default=10000, bounds=(1, None), doc="Size of window"
    )
    own_widgets = ("sample_select_warning", "comparisons")

    comparisons = pn.widgets.MultiChoice(
        name="Comparisons",
        description="Choose pairs of sample sets to compare.",
        value=[],
    )
    sample_select_warning = pn.pane.Alert(
        """Select at least 2 sample sets to see this plot.
        Sample sets are selected on the Individuals page""",
        alert_type="warning",
    )
    cmaps = {
        cm.name: cm
        for cm in hv.plotting.util.list_cmaps(
            records=True, category="Categorical", reverse=False
        )
        if cm.name.startswith("glasbey")
    }
    colormap = param.Selector(
        objects=list(cmaps.keys()),
        default="glasbey_dark",
        doc="Holoviews colormap for sample set pairs",
    )

    def __init__(self, **params):
        super().__init__(**params)
        if self.datastore.tsm.ts.time_units != "uncalibrated":
            self.param.mode.objects = ["branch", "site"]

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

    def set_multichoice_options(self):
        """This method dynamically populates the `comparisons` widget with the
        possible sample set pairs of the currently selected sample sets.

        The options show the names of the sets; the value of a choice is the
        pair of sample set ids. If a set was renamed, the chosen pairs stay
        chosen and the browser is told their new labels."""
        selection = self.datastore.selection
        names = selection.names_of(selection.sample_sets_of())
        options = sample_set_pairs(names)
        relabelled = self._chosen_pairs_are_relabelled(options)
        self.comparisons.options = options
        if relabelled:
            # Setting the options does not update the labels the browser
            # holds for the chosen pairs; sending the unchanged value does.
            self.comparisons.param.trigger("value")

    def _chosen_pairs_are_relabelled(self, options: dict) -> bool:
        """Tell whether a chosen pair has another label in `options`."""
        old_labels = {
            pair: label
            for label, pair in dict(self.comparisons.options).items()
        }
        new_labels = {pair: label for label, pair in options.items()}
        return any(
            pair in old_labels
            and pair in new_labels
            and old_labels[pair] != new_labels[pair]
            for pair in self.comparisons.value
        )

    @pn.depends(
        "mode",
        "statistic",
        "window_size",
        "colormap",
        "comparisons.value",
        "mark_outliers",
        "outlier_tail",
    )
    def __panel__(self):
        """Returns the multiway plot.

        Returns:
            pn.Column: The layout for the main content area.
        """
        self.set_multichoice_options()

        tsm = self.datastore.tsm
        windows = windows_from_size(tsm.ts, self.window_size)
        comparisons = list(self.comparisons.value)

        selection = self.datastore.selection
        selected_sample_sets = selection.sample_sets_of()
        selected_sample_sets_ids = list(selected_sample_sets.keys())
        if len(selected_sample_sets_ids) < 2:
            return self.sample_select_warning
        elif self.comparisons.value == []:
            return pn.pane.Markdown(
                "**Select which sample sets to compare to see this plot.**"
            )
        all_sample_sets = selection.sample_sets_of(only_selected=False)
        pairs = [
            (x, y)
            for x, y in comparisons
            if x in all_sample_sets and y in all_sample_sets
        ]
        if pairs == []:
            return pn.pane.Markdown(
                "**Select which sample sets to compare to see this plot.**"
            )
        data = windowed_pairwise_stat(
            tsm.ts,
            all_sample_sets,
            pairs,
            stat=self.statistic,
            windows=windows,
            mode=self.mode,
        )
        names = selection.names_of(all_sample_sets)
        data.columns = [f"{names[x]}-{names[y]}" for x, y in data.columns]
        cmap = self.cmaps[self.colormap]
        colormap_list = process_cmap(cmap.name, provider=cmap.provider)
        colors = {
            sspair: colormap_list[i] for i, sspair in enumerate(data.columns)
        }
        marked = self.outliers_of(data)
        plots = curves_and_boxplots(data, colors, self.statistic, marked)
        return pn.Column(
            plots,
            *self.outlier_notes(),
            pn.pane.Markdown(MULTIWAY_FIG_TEXT[self.statistic]),
        )

    def sidebar(self) -> pn.Card:
        """Returns the content of the sidebar.

        Returns:
            pn.Card: The layout for the sidebar.
        """
        return pn.Card(
            self.param.mode,
            self.param.statistic,
            self.param.window_size,
            self.param.mark_outliers,
            self.param.outlier_tail,
            self.comparisons,
            self.param.colormap,
            collapsed=False,
            title="Multiway statistics plotting options",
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
    sample_sets (SampleSetsTable):  # Assuming SampleSetsTable exists elsewhere
        The SampleSetsTable object for managing sample set information.

    Methods:
    __panel__() -> pn.Column:
        Generates the panel for the "Statistics" page with one-way and
        multi-way plot accordions.
    sidebar() -> pn.Card:
        Creates the sidebar panel for the "Statistics"
    """

    key = "stats"
    title = "Statistics"
    oneway = param.ClassSelector(class_=OnewayStats)
    multiway = param.ClassSelector(class_=MultiwayStats)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.oneway = OnewayStats(datastore=self.datastore)
        self.multiway = MultiwayStats(datastore=self.datastore)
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
                active=[0, 1],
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
            self.sample_sets.sidebar_table,
        )
