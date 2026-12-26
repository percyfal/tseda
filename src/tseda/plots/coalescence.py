"""Rates at which samples coalesce over time, within and between sets."""

import itertools

import numpy as np
import pandas as pd
import panel as pn
import param
from holoviews.plotting.util import process_cmap

from tseda.compute import (
    pair_coalescence_rate,
    relative_cross_rate,
    time_breaks,
)
from tseda.widgets import (
    HasHeight,
    HasLegendPosition,
    HasTitle,
    WindowedCurves,
)
from tseda.widgets.boxplot import DEFAULT_COLORS

from ._base import RecolorsInPlace
from ._coalescence import NO_BINS_TEXT, CoalescencePlot
from .stats import COLORMAPS

NO_PAIRS_TEXT = (
    "**Choose pairs of sample sets to compare** with the comparisons "
    "widget to see the relative cross-coalescence rate."
)
COALESCENCE_TEXT = (
    "**Coalescence rates** - The rate at which pairs of samples coalesce, "
    "estimated in time bins that are equally wide on a log scale and "
    "drawn as steps. A curve named after a sample set is the rate within "
    "the set, which is the inverse of its (haploid) population size if "
    "that is constant in the bin; a curve for two sets (`a & b`) is the "
    "rate between them. Rates of zero, and bins where all pairs have "
    "already coalesced, are left out of the log scale."
)
POPULATION_SIZE_TEXT = " The **population size** is the inverse of the rate."
RELATIVE_TEXT = (
    " The **relative cross-coalescence rate** is the rate between two sets "
    "divided by the mean of the rates within them: it is close to one "
    "while the sets are one population and falls towards zero after they "
    "split."
)
STATISTICS = ["rate", "population size", "relative cross"]

# The colours of the pairs: a large palette of distinct colours (256).
_PAIR_CMAP = COLORMAPS["glasbey_hv"]
PAIR_COLORS = process_cmap(_PAIR_CMAP.name, provider=_PAIR_CMAP.provider)


class CoalescenceRatePlot(
    RecolorsInPlace,
    HasHeight,
    HasLegendPosition,
    HasTitle,
    CoalescencePlot,
):
    """Plot the rate at which pairs of samples coalesce over time.

    Time is on a log axis, in the time units of the tree sequence, in
    `num_bins` bins that are equally wide on that axis. There is one
    curve, drawn as steps, for each sample set (the rate within the set)
    and one for each pair of sample sets chosen with `comparisons` (the
    rate between them). With `statistic="population size"` the curves show
    the inverse of the rates, and with `statistic="relative cross"` only
    the chosen pairs are shown, as the rate between the sets divided by
    the mean of the rates within them.

    The node times must be calibrated, otherwise the plot shows a message.
    The plot is made once and updated: assign to a parameter (or use
    `param.update` for several at once) and it redraws, in code or with
    the widgets of `controls`. Assign a new dict to `sample_sets`, `names`
    or `colors`; changing one in place does not redraw. A pair of a sample
    set that is taken away is dropped from `comparisons`. New colours alone
    are given to the existing curves and the rates are not computed again.

    A curve is labelled by the name of its set, or `<name> & <name>` for a
    pair. If two curves would get the same label, as when a set is named
    `A & B` and there are sets `A` and `B`, the sample set keys are added
    to those labels; choosing names that read well is up to the user.

    Attributes:
        curves: The `WindowedCurves` widget of the drawing, or None if
            nothing is drawn.
        comparisons: The widget to choose pairs with. Each plot has its own.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(8).tree_sequence
        >>> tables = ts.dump_tables()
        >>> tables.time_units = "generations"
        >>> ts = tables.tree_sequence()
        >>> plot = CoalescenceRatePlot(
        ...     ts=ts,
        ...     sample_sets={"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]},
        ...     num_bins=2,
        ... )
        >>> plot.data().columns.tolist()
        ['a', 'b']
        >>> plot.comparisons.value = [("a", "b")]
        >>> plot.data().columns.tolist()
        ['a', 'b', 'a & b']
    """

    _watched = (
        "statistic",
        "num_bins",
        "colors",
        "height",
        "title",
        "legend_position",
    )

    statistic = param.Selector(
        objects=STATISTICS,
        default="rate",
        doc=(
            "What to show: the coalescence rate, its inverse (the "
            "population size), or the rate between two sets relative to "
            "the rates within them."
        ),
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
    colors = param.Dict(
        default={},
        doc=(
            "Mapping from sample set name to colour of its curve. Names "
            "without an entry get a colour from the default cycle."
        ),
    )

    def _setup(self) -> None:
        self.curves: WindowedCurves | None = None
        self._refreshing = False
        self._chosen: list[tuple] = []
        self.comparisons = pn.widgets.MultiChoice(
            name="Comparisons",
            description="Choose pairs of sample sets to compare.",
            value=[],
        )
        self.comparisons.param.watch(self._comparisons_changed, "value")

    def _comparisons_changed(self, event) -> None:
        """Take a choice made in the widget, in code or in the browser."""
        if self._refreshing:
            return
        self._chosen = list(event.new)
        self._redraw()

    def _before_build(self) -> None:
        """Offer the pairs of the current sample sets in `comparisons`.

        The options show the names of the sets; the value of a choice is
        the pair of keys. A chosen pair of a set that is gone is dropped.
        """
        labels = self._curve_labels()
        options = {
            labels[pair]: pair
            for pair in itertools.combinations(self._populated(), 2)
        }
        by_pair = {frozenset(pair): pair for pair in options.values()}
        self._chosen = [
            by_pair[frozenset(pair)]
            for pair in self._chosen
            if frozenset(pair) in by_pair
        ]
        self._refreshing = True
        try:
            self.comparisons.options = options
            self.comparisons.value = list(self._chosen)
        finally:
            self._refreshing = False

    @property
    def controls(self) -> pn.Column:
        """The widgets of the options, with the choice of pairs."""
        options = pn.Param(
            self,
            parameters=["statistic", "num_bins"],
            show_name=False,
            margin=0,
            sizing_mode="stretch_width",
        )
        return self._assemble(
            options, self.comparisons, choosers=[self.comparisons]
        )

    def _rates(self) -> pd.DataFrame:
        """Compute the rates within each set and between the chosen pairs.

        Raises:
            ValueError: If two sample sets have the same name, or the
                sets overlap, or the time bins cannot be chosen.
        """
        sample_sets = self._populated()
        self._labels(sample_sets)  # refuse equal names
        within = [(key, key) for key in sample_sets]
        pairs = within + [
            pair
            for pair in self._chosen
            if pair[0] in sample_sets and pair[1] in sample_sets
        ]
        breaks = time_breaks(
            self.ts, self.num_bins, samples=self._selected_nodes()
        )
        return pair_coalescence_rate(self.ts, sample_sets, pairs, breaks)

    def _shown(self, rates: pd.DataFrame) -> pd.DataFrame:
        """Turn the rates into the table that is drawn, one column a curve.

        Rates of zero or that are not finite are left out (NaN). A bin that
        starts at 0 (the samples are of age 0) has no place on a log axis,
        and the bins before the first one with a value are dropped, so that
        the axis starts where there is something to see.
        """
        pairs = list(rates.columns)
        names = self._curve_labels()
        if self.statistic == "relative cross":
            columns = {
                names[pair]: relative_cross_rate(rates, pair)
                for pair in self._chosen
                if pair in names
            }
            table = pd.DataFrame(columns, index=rates.index)
        else:
            table = rates.copy()
            table.columns = [names[pair] for pair in pairs]
            table = table.where(np.isfinite(table) & (table > 0))
            if self.statistic == "population size":
                table = 1 / table
        table = table[table.index > 0]
        has_value = table.notna().any(axis=1).to_numpy()
        if has_value.any():
            table = table.iloc[has_value.argmax() :]
        return table

    def data(self) -> pd.DataFrame:
        """Compute the table that the plot draws.

        Returns:
            One row per time bin, indexed by the start of the bin, and one
            column per curve: the name of each sample set, then
            `<name> & <name>` for each chosen pair; only the pairs for
            `statistic="relative cross"`. Labels that two curves would
            share get the sample set keys added. A bin that starts at 0,
            and the bins before the first one with a value, are left out.

        Raises:
            ValueError: If there is no tree sequence or no sample set, the
                times are not calibrated, the samples have different ages,
                two sample sets have the same name, or the time bins
                cannot be chosen.
        """
        problem = self._problem()
        if problem is not None:
            raise ValueError(problem.replace("*", ""))
        return self._shown(self._rates())

    def _curve_colors(self) -> dict[str, str]:
        """Return the colour of every curve that can be drawn.

        A set has the colour given for its name, or one of the default
        palette by its place. A pair of sets has a colour of the large
        palette `PAIR_COLORS`, after as many colours as there are sets, and
        it depends only on the pair, so it does not change when other
        pairs are chosen. All colours are given explicitly: curves left
        without one are all drawn in one colour in the browser.
        """
        labels = self._curve_labels()
        keys = list(self._populated())
        palette = DEFAULT_COLORS
        pair_palette = PAIR_COLORS
        colors = {}
        for place, key in enumerate(keys):
            name = self._name_of(key)
            colors[labels[(key, key)]] = self.colors.get(
                name, palette[place % len(palette)]
            )
        for place, pair in enumerate(itertools.combinations(keys, 2)):
            colors[labels[pair]] = pair_palette[
                (len(keys) + place) % len(pair_palette)
            ]
        return colors

    def _recolor(self) -> bool:
        if self.curves is None:
            return False
        self.curves.colors = self._curve_colors()
        return True

    def _message(self, text: str) -> list:
        self.curves = None
        return super()._message(text)

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        problem = self._problem()
        if problem is not None:
            self._labels(self._populated())
            return self._message(problem)
        if self.statistic == "relative cross" and not self._chosen:
            self._labels(self._populated())  # refuse equal names
            return self._message(NO_PAIRS_TEXT)
        try:
            table = self._shown(self._rates())
        except ValueError as error:
            if "oldest node" in str(error):
                return self._message(NO_BINS_TEXT)
            raise
        relative = self.statistic == "relative cross"
        ylabel = {
            "rate": "Coalescence rate",
            "population size": "Population size (1 / rate)",
            "relative cross": "Relative cross-coalescence rate",
        }[self.statistic]
        self.curves = WindowedCurves(
            data=table,
            colors=self._curve_colors(),
            steps=True,
            logx=True,
            logy=not relative,
            xlabel=f"Time ({self.ts.time_units})",
            ylabel=ylabel,
            height=self.height,
            title=self.title,
            legend_position=self.legend_position,
        )
        text = COALESCENCE_TEXT
        if self.statistic == "population size":
            text += POPULATION_SIZE_TEXT
        if relative:
            text += RELATIVE_TEXT
        return [
            self.curves,
            pn.pane.Markdown(text, sizing_mode="stretch_width"),
        ]
