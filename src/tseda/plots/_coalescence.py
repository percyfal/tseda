"""What the plots of coalescence rates share."""

import itertools

import panel as pn
import tskit

from tseda.compute import curve_labels
from tseda.compute._checks import check_disjoint

from ._base import SampleSetsPlot

NO_PLOT_TEXT = "**Give a tree sequence and sample sets to see this plot.**"
UNCALIBRATED_TEXT = (
    "**This plot needs calibrated node times.** The time units of the tree "
    "sequence are uncalibrated, so coalescence rates in generations cannot "
    "be estimated."
)
DIFFERENT_AGES_TEXT = (
    "**This plot needs contemporaneous samples.** The samples of the sample "
    "sets do not all have the same age, so the first time bin cannot be "
    "chosen."
)
NO_BINS_TEXT = (
    "**The time bins cannot be chosen.** The oldest node must be older "
    "than one time unit."
)


class CoalescencePlot(SampleSetsPlot):
    """Base of the plots of coalescence rates of sample sets over time.

    It holds the checks of the input and the labels of the curves, which
    the plots of rates share. A subclass writes `_build`, and `_message`
    with the widget attribute of the drawing set to None, as in
    `TreeSequencePlot`.
    """

    def _problem(self) -> str | None:
        """Return the text to show instead of the plot, or None.

        Raises:
            ValueError: If sample sets overlap or repeat a sample.
        """
        if self.ts is None or not self._populated():
            return NO_PLOT_TEXT
        if self.ts.time_units == tskit.TIME_UNITS_UNCALIBRATED:
            return UNCALIBRATED_TEXT
        check_disjoint(self._populated())  # invalid, not just unusable
        ages = self.ts.nodes_time[self._selected_nodes()]
        if ages.min() != ages.max():
            return DIFFERENT_AGES_TEXT
        return None

    def _selected_nodes(self) -> list[int]:
        """Return the sample nodes of the sample sets that are drawn."""
        return [node for nodes in self._populated().values() for node in nodes]

    def _curve_labels(self) -> dict[tuple, str]:
        """Label every possible curve: each set and each pair of sets.

        All the curves are labelled together, so that a label does not
        change when a pair is chosen or not.
        """
        keys = list(self._populated())
        names = {key: self._name_of(key) for key in keys}
        pairs = [(key, key) for key in keys]
        pairs += list(itertools.combinations(keys, 2))
        return curve_labels(names, pairs)

    def _message(self, text: str) -> list:
        """Return the contents of the plot when there is a message."""
        return [pn.pane.Markdown(text, sizing_mode="stretch_width")]
