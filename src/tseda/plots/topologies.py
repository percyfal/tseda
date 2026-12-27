"""Weights of the topologies that relate sample sets, along the genome."""

import pandas as pd
import panel as pn
import param

from tseda.compute import (
    topology_weights,
    window_breakpoints,
    windows_from_size,
)
from tseda.compute._checks import check_disjoint
from tseda.compute.topologies import MAX_GROUPS, MIN_GROUPS
from tseda.widgets import (
    HasHeight,
    HasLegendPosition,
    HasTitle,
    HasXRange,
    StackedArea,
)

from ._base import SampleSetsPlot

DEFAULT_WINDOWS = 40

NO_PLOT_TEXT = (
    f"**Give a tree sequence and {MIN_GROUPS} to {MAX_GROUPS} sample "
    "sets to see this plot.**"
)
WRONG_NUMBER_TEXT = (
    f"**Give {MIN_GROUPS} to {MAX_GROUPS} sample sets.** The topologies "
    "that relate the sample sets are unrooted, and fewer than four sets "
    "have only one, while more than five have too many to tell apart."
)
TOPOLOGIES_TEXT = (
    "**Topology weights** - Along the genome, the weight of each unrooted "
    "topology that relates the sample sets: the fraction of the ways to "
    "take one sample from each set whose subtree has that topology, "
    "averaged over the trees of a window and weighted by the length each "
    "covers. A topology is written in newick with the last sample set "
    "beside the rest, `((A,B),C,D)`. Method: Martin and Van Belleghem "
    "(2017), *Genetics* 206(1):429-438, doi:10.1534/genetics.116.194720."
)


class TopologyWeightsPlot(
    HasHeight,
    HasTitle,
    HasLegendPosition,
    HasXRange,
    SampleSetsPlot,
):
    """Plot the weights of the unrooted topologies along the genome.

    The weights are those of the topology weighting of Martin and Van
    Belleghem (2017), the method of the program Twisst: for each window
    (of about `window_size`, or one of 40 equal windows by default), the
    fraction of the sets of samples with one sample from each of 4 or 5
    sample sets whose subtree has each unrooted topology, drawn as stacked
    areas. The weight of a window is the mean over its trees, weighted by
    the length that each covers; at most `trees_per_window` trees of a
    window are counted, spread evenly, as counting is slow. The
    topologies are the columns of `data()`, written
    in newick with the names of the sample sets.

    The sample sets are given in order, and the last one is written beside
    the rest in the topologies. Fewer than four or more than five sets
    show a message. The plot is made once and updated: assign to a
    parameter (or use `param.update` for several at once) and it redraws,
    in code or with the widgets of `controls`. Assign a new dict to
    `sample_sets` or `names`; changing one in place does not redraw.

    References:
        Martin SH, Van Belleghem SM (2017). Exploring evolutionary
        relationships across the genome using topology weighting.
        Genetics 206(1):429-438. doi:10.1534/genetics.116.194720

    Attributes:
        areas: The `StackedArea` widget of the drawing, or None if
            nothing is drawn.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(8).tree_sequence
        >>> plot = TopologyWeightsPlot(
        ...     ts=ts,
        ...     sample_sets={"a": [0], "b": [2], "c": [4], "d": [6]},
        ... )
        >>> plot.data().shape
        (40, 3)
    """

    _watched = (
        "window_size",
        "trees_per_window",
        "height",
        "title",
        "legend_position",
        "x_range",
    )

    window_size = param.Integer(
        default=None,
        bounds=(1, None),
        allow_None=True,
        doc=(
            "Approximate size of a window in sequence coordinates. By "
            f"default (`None`) the sequence is cut into {DEFAULT_WINDOWS} "
            "equal windows, whatever its length."
        ),
    )
    trees_per_window = param.Integer(
        default=20,
        bounds=(1, None),
        label="Trees per window",
        doc=(
            "The most trees that are counted in a window, spread evenly. "
            "Counting takes about 20 ms per tree for four sample sets, so "
            "a larger number is slower and more exact."
        ),
    )

    def _setup(self) -> None:
        self.areas: StackedArea | None = None

    @property
    def controls(self) -> pn.viewable.Viewable:
        """The widgets of the options of the plot."""
        options = pn.Param(
            self,
            parameters=["window_size", "trees_per_window"],
            show_name=False,
            margin=0,
            sizing_mode="stretch_width",
        )
        return self._assemble(options)

    def _problem(self) -> str | None:
        """Return the text to show instead of the plot, or None.

        Raises:
            ValueError: If sample sets overlap or repeat a sample.
        """
        sample_sets = self._populated()
        if self.ts is None or not sample_sets:
            return NO_PLOT_TEXT
        check_disjoint(sample_sets)  # invalid, not just unusable
        if not MIN_GROUPS <= len(sample_sets) <= MAX_GROUPS:
            return WRONG_NUMBER_TEXT
        return None

    def _windows(self):
        """Return the window breakpoints from `window_size`."""
        if self.window_size is None:
            return window_breakpoints(self.ts, DEFAULT_WINDOWS)
        return windows_from_size(self.ts, self.window_size)

    def data(self) -> pd.DataFrame:
        """Compute the table that the plot draws.

        Returns:
            One row per window, indexed by window start, and one column
            per unrooted topology; see `tseda.compute.topology_weights`.
            The columns are named with the names of the sample sets.

        Raises:
            ValueError: If there is no tree sequence, there are too few or
                too many sample sets, sample sets overlap or have the same
                name, or a node is not a sample.
        """
        problem = self._problem()
        if problem is not None:
            raise ValueError(problem.replace("*", ""))
        sample_sets = self._populated()
        names = self._labels(sample_sets)
        named = dict(zip(names, sample_sets.values(), strict=True))
        return topology_weights(
            self.ts,
            named,
            windows=self._windows(),
            trees_per_window=self.trees_per_window,
        )

    def _message(self, text: str) -> list:
        self.areas = None
        return [pn.pane.Markdown(text, sizing_mode="stretch_width")]

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        problem = self._problem()
        if problem is not None:
            self._labels(self._populated())  # refuse equal names
            return self._message(problem)
        weights = self.data()
        ends = self._windows()[1:]
        weights.index = pd.MultiIndex.from_arrays(
            [weights.index.to_numpy(), ends], names=["start", "end"]
        )
        self.areas = StackedArea(
            data=weights,
            ylabel="Weight",
            height=self.height,
            title=self.title,
            legend_position=self.legend_position,
            x_range=self.x_range,
        )
        return [
            self.areas,
            pn.pane.Markdown(TOPOLOGIES_TEXT, sizing_mode="stretch_width"),
        ]
