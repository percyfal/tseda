"""Coalescence page.

The page shows the plots of coalescence rates and of edges:
the marginal rates over time, the rates along the genome and over time,
and the edges of the tree sequence over the genome and time.
"""

import holoviews as hv
import panel as pn
import param
from bokeh.models import Range1d

from tseda import config
from tseda.plots import CoalescenceRatePlot, EdgePlot, WindowedCoalescencePlot
from tseda.selection import drop_empty

from .core import FollowsSelection, View

BORDER_LEFT = 100
BORDER_RIGHT = 20

hv.extension("bokeh")
pn.extension(sizing_mode="stretch_width")


def option_card(plot, title: str) -> pn.Card:
    """Return a sidebar card with the controls of a plot.

    Args:
        plot: The plot whose `controls` are shown.
        title: Title of the card.

    Returns:
        The card.
    """
    return pn.Card(
        plot.controls,
        collapsed=False,
        title=title,
        header_background=config.SIDEBAR_BACKGROUND,
        active_header_background=config.SIDEBAR_BACKGROUND,
        styles=config.VCARD_STYLE,
    )


class _SampleSetsView(FollowsSelection, View):
    """View of a coalescence plot of sample sets.

    The plot itself, with its options, is in `tseda.plots` and knows
    nothing about the datastore. This page reads the current selection each
    time it is shown and gives it to the plot, and shows the options of the
    plot in the sidebar.

    The options in `plot_options` are given to the plot when it is made,
    so that it is drawn once, not again for each option set afterwards.

    Attributes:
        plot: The plot of this view.
        sample_select_warning: Alert shown when no sample set is selected.
    """

    own_widgets = ("sample_select_warning",)

    sample_select_warning = pn.pane.Alert(
        """Select at least 1 sample set to see this plot.
        Sample sets are selected on the Individuals page""",
        alert_type="warning",
    )

    #: Title of the card of the options in the sidebar.
    card_title = ""
    #: Text of the tooltip.
    tooltip_text = ""
    #: Whether the plot has a `colors` option.
    has_colors = False

    def _make_plot(self, **options):
        raise NotImplementedError

    def __init__(self, plot_options: dict | None = None, **params):
        super().__init__(**params)
        self.plot = self._make_plot(**(plot_options or {}))
        self._follow_selection()

    @property
    def tooltip(self) -> pn.widgets.TooltipIcon:
        """Return the tooltip of the view."""
        return pn.widgets.TooltipIcon(value=self.tooltip_text)

    def _update_plot(self) -> None:
        """Give the plot the current selection."""
        selection = self.datastore.selection
        # A sample set whose individuals have no nodes has nothing to plot.
        sample_sets = drop_empty(selection.sample_sets_of())
        update = {
            "sample_sets": sample_sets,
            "names": selection.names_of(sample_sets),
        }
        if self.has_colors:
            update["colors"] = selection.colors_of(sample_sets)
        self.plot.param.update(**update)

    def __panel__(self) -> pn.Column | pn.pane.Alert:
        """Return the plot, drawn from the current selection.

        Returns:
            The layout of the plot, or an alert if no sample set is
            selected.
        """
        self._update_plot()
        if len(self.plot.sample_sets) < 1:
            return self.sample_select_warning
        return self.plot.__panel__()

    def sidebar(self) -> pn.Card:
        """Return the options of the plot for the sidebar."""
        return option_card(self.plot, self.card_title)


class CoalescenceRates(_SampleSetsView):
    """View of the marginal coalescence rates over time."""

    card_title = "Coalescence rate options"
    tooltip_text = (
        "Marginal coalescence rates over time, within and between sample "
        "sets. The colors can be modified in the sample set editor page."
    )
    has_colors = True

    def _make_plot(self, **options) -> CoalescenceRatePlot:
        return CoalescenceRatePlot(ts=self.datastore.tsm.ts, **options)


class WindowedCoalescence(_SampleSetsView):
    """View of the coalescence rates along the genome and over time."""

    card_title = "Windowed coalescence options"
    tooltip_text = (
        "Coalescence rate of one sample set, or between two, in genomic "
        "windows and time bins."
    )

    def _make_plot(self, **options) -> WindowedCoalescencePlot:
        return WindowedCoalescencePlot(ts=self.datastore.tsm.ts, **options)


class Edges(View):
    """View of the edges of the tree sequence over the genome and time.

    The plot needs the tree sequence only, so it does not follow the
    selection. The options in `plot_options` are given to the plot when it
    is made, so that it is drawn once.

    Attributes:
        plot: The `EdgePlot` of this view.
    """

    card_title = "Edge plot options"

    def __init__(self, plot_options: dict | None = None, **params):
        super().__init__(**params)
        self.plot = EdgePlot(ts=self.datastore.tsm.ts, **(plot_options or {}))

    @property
    def tooltip(self) -> pn.widgets.TooltipIcon:
        """Return the tooltip of the view."""
        return pn.widgets.TooltipIcon(
            value="Edges as segments over the genome, by time of the edge."
        )

    def __panel__(self) -> pn.Column:
        """Return the plot."""
        return self.plot.__panel__()

    def sidebar(self) -> pn.Card:
        """Return the options of the plot for the sidebar."""
        return option_card(self.plot, self.card_title)


class CoalescencePage(View):
    """The "Coalescence" page.

    Attributes:
        key: The unique key of the page ("coalescence").
        title: The title of the page ("Coalescence").
        rates: The view of the marginal coalescence rates.
        windowed: The view of the windowed coalescence rates.
        edges: The view of the edges.
    """

    key = "coalescence"
    title = "Coalescence"
    rates = param.ClassSelector(class_=CoalescenceRates)
    windowed = param.ClassSelector(class_=WindowedCoalescence)
    edges = param.ClassSelector(class_=Edges)

    def __init__(self, **params):
        super().__init__(**params)
        # One x range for the plots along the genome, so that zooming or
        # panning the position in one does the same in the other. Same
        # borders, and the colour bar above the heatmap instead of beside
        # it, so that the plot areas of the two have the same width. The
        # options are given when the plots are made: a plot is drawn each
        # time it is made or changed, and the edge plot is slow to draw.
        shared = Range1d(start=0, end=self.datastore.tsm.ts.sequence_length)
        align = {
            "colorbar_position": "top",
            "x_range": shared,
            "border_left": BORDER_LEFT,
            "border_right": BORDER_RIGHT,
        }
        self.rates = CoalescenceRates(datastore=self.datastore)
        self.windowed = WindowedCoalescence(
            datastore=self.datastore, plot_options=align
        )
        self.edges = Edges(datastore=self.datastore, plot_options=align)
        self.sample_sets = self.datastore.sample_sets_table

    def __panel__(self) -> pn.Column:
        """Return the main content of the page."""
        return pn.Column(
            pn.Accordion(
                pn.Column(
                    self.rates.tooltip, self.rates, name="Coalescence rates"
                ),
                pn.Column(
                    self.windowed.tooltip,
                    self.windowed,
                    name="Windowed coalescence rates",
                ),
                pn.Column(self.edges.tooltip, self.edges, name="Edges"),
                active=[0, 1, 2],
            )
        )

    def sidebar(self) -> pn.Column:
        """Return the content of the sidebar."""
        return pn.Column(
            pn.pane.HTML(
                "<h2 style='margin: 0;'>Coalescence</h2>",
                sizing_mode="stretch_width",
            ),
            pn.pane.Markdown(
                (
                    "This section shows **coalescence rates** over time "
                    "and along the genome, and the **edges** of the tree "
                    "sequence. The rates need calibrated node times."
                ),
                sizing_mode="stretch_width",
            ),
            self.rates.sidebar(),
            self.windowed.sidebar(),
            self.edges.sidebar(),
            self.sample_sets.sidebar_table,
        )
