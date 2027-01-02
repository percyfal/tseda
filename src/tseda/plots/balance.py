"""Tree balance indexes of sample sets along the genome."""

import pandas as pd
import panel as pn
import param

from tseda.compute import (
    BALANCE_STATS,
    balance_tables,
    defined_fractions,
    window_breakpoints,
    window_means,
    windows_from_size,
)

from .stats import OnewayStatsPlot

PANEL_TEXT = (
    "The panel beside the curves shows how the window values of each "
    "curve are distributed: as boxes (the median, the quartiles, the "
    "whiskers and the outliers), as violins (the density of the values) or "
    "both, as set in the options."
)

COMMON_TEXT = (
    "The tree of a sample set is the tree of the samples of the set alone. "
    "The curves show the mean of the index over the trees in each window, "
    "weighted by the length of each tree in the window (the x axis is the "
    "start of the window, in base pairs; the window size is set in the "
    "options). The values are not normalised: they grow with the number of "
    "samples, so compare sets of the same size."
)

BALANCE_FIG_TEXT = {
    "sackin": (
        "**Tree balance plot, Sackin index** - The sum over the samples of "
        "the number of edges between the sample and the root of its tree. "
        "It is low for balanced trees and high for unbalanced, comb-like "
        "trees."
    ),
    "b1": (
        "**Tree balance plot, B1 index** - The sum over the internal nodes "
        "except the root of one over the largest number of edges from the "
        "node to a sample below it. It is low for unbalanced trees and high "
        "for balanced trees."
    ),
    "b2": (
        "**Tree balance plot, B2 index** - The Shannon entropy (logarithm "
        "base 10) of the probability of reaching each sample from the root "
        "when choosing at random between the children of every node. It is "
        "low for unbalanced trees and high for balanced trees. It is "
        "defined for trees with one root."
    ),
    "colless": (
        "**Tree balance plot, Colless index** - The sum over the internal "
        "nodes of the difference in the number of samples below its two "
        "children. It is 0 for a perfectly balanced tree and high for "
        "unbalanced trees. It is defined only for trees with one root in "
        "which every node has two children."
    ),
}


class BalancePlot(OnewayStatsPlot):
    """Plot a tree balance index of sample sets along the genome.

    Shows one curve and one box per sample set, as `OnewayStatsPlot` does,
    with the same options and controls, except that `statistic` is one of
    `tseda.compute.BALANCE_STATS` and `mode` is not used: the indexes
    need neither sites nor branch lengths. The tree sequence is simplified
    to the samples of each set, and the curve shows the mean of the index
    over the trees in each window.

    The trees of each set are computed once and kept for the same tree
    sequence and sample sets, so that a change of the index, the window
    size, the Z-transform or `accessible` only averages again. New colours
    alone are given to the curves and the boxes, and nothing is computed
    again.

    With `accessible`, only the accessible part of each tree counts in the
    mean. The index of a tree is that of the whole tree: the trees are not
    cut at the edge of an interval.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(8).tree_sequence
        >>> plot = BalancePlot(
        ...     ts=ts,
        ...     sample_sets={"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]},
        ...     window_size=1,
        ... )
        >>> plot.data().round(2).values.tolist()
        [[8.0, 8.0]]
    """

    statistic = param.Selector(
        objects=list(BALANCE_STATS),
        default="sackin",
        doc=(
            "Balance index: `sackin`, `b1`, `b2` or `colless`. Names "
            "correspond to the tskit methods of a tree."
        ),
    )

    def _setup(self) -> None:
        super()._setup()
        self._tables_for = None
        self._tables_cache = {}

    @property
    def controls(self) -> pn.Column:
        """The widgets of the options, with the choice of sets to exclude."""
        options = pn.Param(
            self,
            parameters=[
                "statistic",
                "window_size",
                "z_transform",
                "mark_outliers",
                "outlier_tail",
                "distribution",
            ],
            show_name=False,
            margin=0,
            sizing_mode="stretch_width",
        )
        return self._assemble(options, self.exclude, choosers=[self.exclude])

    def _tables(self) -> dict[str, pd.DataFrame]:
        """Return the trees of each shown set, computed when they change."""
        shown = {
            key: list(nodes)
            for key, nodes in self._drawn_sample_sets().items()
        }
        if self._tables_for is None or not self._is_current(shown):
            self._tables_cache = balance_tables(self.ts, shown)
            self._tables_for = (self.ts, shown)
        return self._tables_cache

    def _is_current(self, shown: dict) -> bool:
        ts, previous = self._tables_for
        return ts is self.ts and list(previous.items()) == list(shown.items())

    def _raw_data(self) -> pd.DataFrame:
        """Average the balance index in windows, before any Z-transform."""
        self._check_names()
        if self.ts is None or len(self._populated()) == 0:
            raise ValueError("A tree sequence and a sample set are needed")
        if len(self._drawn_sample_sets()) == 0:
            raise ValueError("Every sample set is excluded")
        breakpoints = window_breakpoints(
            self.ts, windows_from_size(self.ts, self.window_size)
        )
        data = window_means(
            self._tables(),
            breakpoints,
            self.statistic,
            self._merged_accessible(),
        )
        data.columns = self._names_of(data.columns)
        return data

    def _fractions(self) -> pd.Series:
        """Return the share of the sequence where the index is defined."""
        return defined_fractions(
            self._tables(), self.statistic, self._merged_accessible()
        )

    def _build(self) -> list:
        """Make the contents, or say that the index is defined nowhere."""
        if (
            self.ts is not None
            and len(self._drawn_sample_sets()) > 0
            and (self._fractions() == 0).all()
        ):
            return [
                pn.pane.Markdown(
                    f"**The {self.statistic} index is not defined for "
                    "these trees.** "
                    + BALANCE_FIG_TEXT[self.statistic].split(" - ", 1)[1]
                )
            ]
        return super()._build()

    def _caption_text(self) -> str:
        fractions = self._fractions()
        defined = ", ".join(
            f"{self._name_of(key)} {100 * share:.0f}%"
            for key, share in fractions.items()
        )
        where = (
            "accessible sequence"
            if self.accessible is not None
            else ("sequence")
        )
        return (
            f"{BALANCE_FIG_TEXT[self.statistic]} {COMMON_TEXT} "
            f"{PANEL_TEXT} Share of the {where} where the index is "
            f"defined: {defined}."
        )
