"""Rates at which samples coalesce, along the genome and over time."""

import numpy as np
import pandas as pd
import panel as pn
import param

from tseda.compute import (
    pair_coalescence_rate,
    time_breaks,
    windows_from_size,
)
from tseda.widgets import (
    BinnedHeatmap,
    HasBorders,
    HasColorbarPosition,
    HasHeight,
    HasTitle,
    HasXRange,
)

from ._coalescence import NO_BINS_TEXT, CoalescencePlot

TOO_FEW_BINS_TEXT = (
    "**Use more time bins.** With the samples at time 0 the first bin "
    "starts at 0, which a log axis cannot show, so one bin leaves "
    "nothing to draw."
)
WINDOWED_TEXT = (
    "**Windowed coalescence rates** - The rate at which pairs of samples "
    "coalesce, in genomic windows (horizontal) and in time bins that are "
    "equally wide on a log scale (vertical). A set by itself shows the "
    "rate within it; two sets show the rate between them. Rates of zero, "
    "and bins where all pairs have already coalesced, are blank."
)
POPULATION_SIZE_TEXT = " The **population size** is the inverse of the rate."
STATISTICS = ["rate", "population size"]


class WindowedCoalescencePlot(
    HasHeight,
    HasTitle,
    HasXRange,
    HasBorders,
    HasColorbarPosition,
    CoalescencePlot,
):
    """Plot coalescence rates along the genome and over time as a heatmap.

    The genome is cut into windows of about `window_size` (horizontal)
    and time into `num_bins` bins that are equally wide on a log axis
    (vertical). The colour of a cell is the rate at which pairs of samples
    coalesce in that window and bin. One pair is shown at a time, chosen
    with the `pair_select` widget: a sample set (the rate within it) or
    two sample sets (the rate between them). In code, set its value to
    `(key, key)` for one sample set and to `(key, other)` for two, as in
    `plot.pair_select.value = ("a", "b")`. With
    `statistic="population size"` the colour is the inverse of the rate.

    The node times must be calibrated, otherwise the plot shows a message.
    The plot is made once and updated: assign to a parameter (or use
    `param.update` for several at once) and it redraws, in code or with
    the widgets of `controls`. Assign a new dict to `sample_sets` or
    `names`; changing one in place does not redraw. A pair of a set that is
    taken away goes back to the first sample set.

    Attributes:
        heatmap: The `BinnedHeatmap` widget of the drawing, or None if
            nothing is drawn.
        pair_select: The widget to choose the pair with. Each plot has its
            own.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(8, span=100).tree_sequence
        >>> tables = ts.dump_tables()
        >>> tables.time_units = "generations"
        >>> ts = tables.tree_sequence()
        >>> plot = WindowedCoalescencePlot(
        ...     ts=ts,
        ...     sample_sets={"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]},
        ...     window_size=50,
        ...     num_bins=3,
        ... )
        >>> plot.data().shape
        (2, 2)
    """

    _watched = (
        "statistic",
        "num_bins",
        "window_size",
        "log_colour",
        "height",
        "title",
        "x_range",
        "border_left",
        "border_right",
        "colorbar_position",
    )

    statistic = param.Selector(
        objects=STATISTICS,
        default="rate",
        doc="What to show: the coalescence rate or its inverse.",
    )
    num_bins = param.Integer(
        default=20,
        bounds=(1, 500),
        label="Time bins",
        doc=(
            "Number of time bins between the age of the samples and the "
            "oldest node, equally wide on a log axis."
        ),
    )
    window_size = param.Integer(
        default=50000,
        bounds=(1, None),
        doc="Size of window",
    )
    log_colour = param.Boolean(
        default=True,
        doc="Colour the rates on a log scale.",
    )

    def _setup(self) -> None:
        self.heatmap: BinnedHeatmap | None = None
        self._refreshing = False
        self._pair: tuple | None = None
        self.pair_select = pn.widgets.Select(
            name="Pair",
            description=(
                "A sample set, for the rate within it, or two sample sets, "
                "for the rate between them."
            ),
        )
        self.pair_select.param.watch(self._pair_changed, "value")

    def _pair_changed(self, event) -> None:
        """Take a choice made in the widget, in code or in the browser."""
        if self._refreshing:
            return
        self._pair = event.new
        self._redraw()

    def _before_build(self) -> None:
        """Offer the sample sets and their pairs in `pair_select`."""
        labels = self._curve_labels()
        by_pair = {frozenset(pair): pair for pair in labels}
        if self._pair is not None:
            self._pair = by_pair.get(frozenset(self._pair))
        if self._pair is None and labels:
            self._pair = next(iter(labels))
        self._refreshing = True
        try:
            self.pair_select.options = {
                label: pair for pair, label in labels.items()
            }
            self.pair_select.value = self._pair
        finally:
            self._refreshing = False

    @property
    def controls(self) -> pn.Column:
        """The widgets of the options, with the choice of the pair."""
        options = pn.Param(
            self,
            parameters=[
                "statistic",
                "num_bins",
                "window_size",
                "log_colour",
            ],
            show_name=False,
            margin=0,
            sizing_mode="stretch_width",
        )
        return self._assemble(
            self.pair_select, options, choosers=[self.pair_select]
        )

    def _rates(self) -> tuple[pd.DataFrame, float, float]:
        """Compute the table of the chosen pair and where its bins end.

        Returns:
            The rates, with a row for each time bin and a column for each
            window, indexed by their starts, then the end of the last
            window and the end of the last time bin.
        """
        sample_sets = self._populated()
        self._labels(sample_sets)  # refuse equal names
        breaks = time_breaks(
            self.ts, self.num_bins, samples=self._selected_nodes()
        )
        windows = windows_from_size(self.ts, self.window_size)
        rates = pair_coalescence_rate(
            self.ts, sample_sets, [self._pair], breaks, windows=windows
        )
        table = rates[self._pair].unstack(level=0)
        # The last bin runs to infinity; a bin from 0 has no place on a
        # log axis.
        table = table.iloc[:-1]
        table = table[table.index > 0]
        table = table.where(np.isfinite(table) & (table > 0))
        if self.statistic == "population size":
            table = 1 / table
        return table, float(windows[-1]), float(breaks[-2])

    def data(self) -> pd.DataFrame:
        """Compute the table that the plot draws.

        Returns:
            One row per time bin, indexed by the start of the bin, and one
            column per genomic window, indexed by the start of the window,
            for the chosen pair. A bin that starts at 0, the last bin
            (which runs to infinity), and values that are zero or not
            finite are left out (the first two as rows, the others as
            NaN).

        Raises:
            ValueError: If there is no tree sequence or no sample set, the
                times are not calibrated, the samples have different ages,
                two sample sets have the same name, or the time bins
                cannot be chosen.
        """
        problem = self._problem()
        if problem is not None:
            raise ValueError(problem.replace("*", ""))
        return self._rates()[0]

    def _message(self, text: str) -> list:
        self.heatmap = None
        return super()._message(text)

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        problem = self._problem()
        if problem is not None:
            self._labels(self._populated())
            return self._message(problem)
        try:
            table, xend, yend = self._rates()
        except ValueError as error:
            if "oldest node" in str(error):
                return self._message(NO_BINS_TEXT)
            raise
        if table.empty:
            return self._message(TOO_FEW_BINS_TEXT)
        label = self._curve_labels()[self._pair]
        population = self.statistic == "population size"
        self.heatmap = BinnedHeatmap(
            data=table,
            xend=xend,
            yend=yend,
            logy=True,
            logz=self.log_colour,
            xlabel="Position",
            ylabel=f"Time ({self.ts.time_units})",
            clabel=(
                f"{label}: " + ("population size" if population else "rate")
            ),
            height=self.height,
            title=self.title,
            x_range=self.x_range,
            border_left=self.border_left,
            border_right=self.border_right,
            colorbar_position=self.colorbar_position,
        )
        text = WINDOWED_TEXT + (POPULATION_SIZE_TEXT if population else "")
        return [
            self.heatmap,
            pn.pane.Markdown(text, sizing_mode="stretch_width"),
        ]
