"""Genealogical nearest neighbours (GNN) of samples and haplotypes."""

import pandas as pd
import panel as pn
import param
from bokeh.models import DataRange1d

from tseda.compute import gnn_haplotypes, gnn_samples, windows_from_size
from tseda.widgets import (
    HasHeight,
    HasLegendPosition,
    HasTitle,
    StackedArea,
    StackedBar,
)

from ._base import SampleSetsPlot

NO_PLOT_TEXT = "**Give a sample set to see this plot.**"
BAR_TEXT = (
    "**GNN bar plot** - The genealogical nearest neighbours (GNN) of each "
    "sample, averaged over the genome: one bar per sample, grouped by "
    "sample set. A bar is divided in colours that give the proportion of "
    "the nearest neighbours of the sample that belong to each sample set, "
    "so a sample that is mostly related to its own set has a bar of mostly "
    "its own colour. Hover over a bar to see its sample and individual."
)
NO_HAPLOTYPE_TEXT = "**Give a sample set and a node to see this plot.**"


class _GNNPlot(SampleSetsPlot):
    """What the two GNN plots have in common: the colours of the sets.

    The sample sets of a GNN plot must not overlap. A change of `colors`
    alone does not compute the GNN again: the widgets of the drawing get
    the new colours (a subclass writes `_recolor`). Any other change
    redraws the plot, and so does a change of colours together with
    another, or after a drawing that failed (for example, because two
    sample sets overlap): it is tried again.
    """

    _watched = ("colors",)

    colors = param.Dict(
        default={},
        doc=(
            "Mapping from sample set name to colour. Names without an "
            "entry get a colour from a default palette."
        ),
    )

    def _label_colors(self, sample_sets: dict) -> dict[str, str]:
        """Return the colour of each label, if `colors` has one."""
        return {
            label: self.colors[label]
            for label in self._labels(sample_sets)
            if label in self.colors
        }

    # Set while a drawing is made; it stays set if the drawing fails, so
    # that what is left of an earlier one is not given new colours.
    _stale = False

    def _redraw(self) -> None:
        self._stale = True
        super()._redraw()
        self._stale = False

    def _update(self, *events) -> None:
        """Redraw after a change; new colours alone only restyle."""
        only_colors = {event.name for event in events} == {"colors"}
        if only_colors and not self._stale and self._recolor():
            return
        super()._update(*events)

    def _recolor(self) -> bool:
        """Give the widgets of the drawing the current colours.

        Returns:
            Whether there is a drawing to give them to; if not, the
            colours are used when the plot is drawn.

        Raises:
            ValueError: If two sample sets have the same name.
        """
        raise NotImplementedError


class GNNHaplotypePlot(HasHeight, HasLegendPosition, _GNNPlot):
    """Plot the GNN of haplotypes along the genome.

    Shows one area plot for each node in `nodes`, for example the two
    nodes of a diploid individual. The plot gives, for windows of
    `window_size`, the proportion of the nearest neighbours of the node in
    each sample set. The plot is made once and updated: assign to a
    parameter (or use `param.update` for several at once) and it redraws,
    whether the parameter is changed in code or with the widgets of
    `controls`. Assign a new dict to `sample_sets`, `names` or `colors`,
    and a new list to `nodes`; changing one in place does not redraw. New
    colours alone are given to the existing plots and the GNN is not
    computed again.

    Attributes:
        areas: The `StackedArea` widget of each node of the drawing, in the
            order of `nodes`; empty if nothing is drawn.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> plot = GNNHaplotypePlot(
        ...     ts=ts,
        ...     sample_sets={"a": [0, 1], "b": [2, 3]},
        ...     nodes=[0, 2],
        ...     window_size=1,
        ... )
        >>> plot.data().shape
        (2, 2)
    """

    _watched = (
        "nodes",
        "window_size",
        "link_x_axes",
        "height",
        "legend_position",
    )

    height = param.Integer(
        default=300,
        doc="Height in pixels of the plot of each haplotype.",
    )
    nodes = param.List(
        default=[],
        doc=(
            "Sample node ids (haplotypes) to plot, one plot each, in this "
            "order. A node may occur once."
        ),
    )
    window_size = param.Integer(
        default=10000, bounds=(1, None), doc="Size of window"
    )
    link_x_axes = param.Boolean(
        default=True,
        label="Link x-axes",
        doc=(
            "Zoom and pan the plots of the haplotypes together. They keep "
            "their own x-axes if this is off."
        ),
    )

    def _setup(self) -> None:
        self.areas: list[StackedArea] = []

    def _recolor(self) -> bool:
        if not self.areas:
            return False
        colors = self._label_colors(self._populated())
        for area in self.areas:
            area.colors = colors
        return True

    @property
    def controls(self) -> pn.Column:
        """The widgets of the options: window size and linked axes."""
        return self._assemble(
            pn.Param(
                self,
                parameters=["window_size", "link_x_axes"],
                show_name=False,
                margin=0,
                sizing_mode="stretch_width",
            )
        )

    def _checked_nodes(self) -> list[int]:
        """Return `nodes` as integers.

        Raises:
            ValueError: If a node occurs more than once.
        """
        nodes = [int(node) for node in self.nodes]
        if len(set(nodes)) != len(nodes):
            raise ValueError("A node may occur only once in `nodes`")
        return nodes

    def data(self) -> pd.DataFrame:
        """Compute the GNN proportions of the nodes in windows.

        Returns:
            One row per node and window, indexed by (node, start, end), and
            one column per sample set, named by `names`.

        Raises:
            ValueError: If there is no tree sequence, no node or no sample
                set, if a node occurs more than once, or if two sample sets
                have the same name.
        """
        nodes = self._checked_nodes()
        sample_sets = self._populated()
        labels = self._labels(sample_sets)
        if self.ts is None or not nodes or not sample_sets:
            raise ValueError(
                "A tree sequence, a node and a sample set are needed"
            )
        windows = windows_from_size(self.ts, self.window_size)
        data = gnn_haplotypes(self.ts, nodes, sample_sets, windows)
        data.columns = labels
        return data

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        nodes = self._checked_nodes()
        sample_sets = self._populated()
        self._labels(sample_sets)  # refuse equal names, whatever is drawn
        if self.ts is None or not nodes or not sample_sets:
            self.areas = []
            return [pn.pane.Markdown(NO_HAPLOTYPE_TEXT)]
        data = self.data()
        colors = self._label_colors(sample_sets)
        # One range shared by the plots links their x-axes. It is made for
        # each drawing, so a new node or window size starts unzoomed.
        x_range = DataRange1d() if self.link_x_axes else None
        self.areas = [
            StackedArea(
                data=data.xs(node, level="node"),
                colors=colors,
                x_range=x_range,
                height=self.height,
                legend_position=self.legend_position,
            )
            for node in nodes
        ]
        contents = []
        for i, (node, area) in enumerate(zip(nodes, self.areas, strict=True)):
            contents.append(
                pn.pane.Markdown(f"### Haplotype {i} (sample id {node})")
            )
            contents.append(area)
        return contents


class GNNBarPlot(HasHeight, HasLegendPosition, HasTitle, _GNNPlot):
    """Plot the GNN of every sample as stacked bars, grouped by sample set.

    Each bar is a sample node and its segments are the proportions of its
    nearest neighbours in each sample set. The bars are grouped by the
    sample set of the node, and can be sorted by the proportion of one set.
    The plot is updated as described for `GNNHaplotypePlot`.

    Attributes:
        bars: The `StackedBar` widget of the drawing, or None if nothing is
            drawn. It is a new widget at each redraw, but not when only
            `colors` changes; watch this parameter to follow it, for
            example to link its `highlighted` bars to another plot.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> plot = GNNBarPlot(ts=ts, sample_sets={"a": [0, 1], "b": [2, 3]})
        >>> plot.data().shape
        (4, 2)
        >>> plot.param.sorting.objects
        ['', 'a', 'b']
    """

    _watched = (
        "individual_names",
        "sorting",
        "sort_order",
        "height",
        "title",
        "legend_position",
    )

    height = param.Integer(doc="Height in pixels of the bars.")
    title = param.String(doc="Title of the bars.")
    individual_names = param.Dict(
        default={},
        doc=(
            "Individual id mapped to its name, shown with the id when "
            "hovering over a bar. A bar of an individual without a name "
            "shows no name."
        ),
    )
    sorting = param.Selector(
        doc=(
            "Name of the sample set to sort the bars by, within each "
            "group; the empty string or None keeps the order of the "
            "samples. The options are the plotted sample sets, and a "
            "choice that is no longer among them goes back to None. It is "
            "not checked when set, so that it can be changed together with "
            "`sample_sets`."
        ),
        allow_None=True,
        default=None,
        check_on_set=False,
        objects=[""],
        label="Sort by",
    )
    sort_order = param.Selector(
        doc="Select the sorting order.",
        objects=["Ascending", "Descending"],
        default="Ascending",
    )
    bars = param.ClassSelector(
        class_=StackedBar,
        default=None,
        doc=(
            "The bar widget of the drawing, or None if nothing is drawn. "
            "The plot sets it; read it and watch it, do not assign it."
        ),
    )

    def _setup(self) -> None:
        self._offer_sorting()
        if self.sorting not in (None, *self.param.sorting.objects):
            raise ValueError(
                f"Cannot sort by {self.sorting!r}; use one of "
                f"{self.param.sorting.objects} or None"
            )

    @property
    def controls(self) -> pn.Column:
        """The widgets of the options: what to sort by, and the direction."""
        # The direction has no effect until a sort column is chosen.
        sort_order = pn.widgets.Select.from_param(
            self.param.sort_order,
            disabled=pn.bind(lambda sorting: not sorting, self.param.sorting),
        )
        return self._assemble(self.param.sorting, sort_order)

    def _offer_sorting(self) -> None:
        """Offer the plotted sample sets as sort options."""
        plotted = self._labels(self._populated())
        self.param.sorting.objects = ["", *plotted]

    def _fix_sorting(self) -> bool:
        """Clear a sort choice that is no longer among the plotted sets.

        Returns:
            Whether the choice was changed (which redraws the plot).
        """
        self._offer_sorting()
        if self.sorting in (None, *self.param.sorting.objects):
            return False
        self.sorting = None
        return True

    def _update(self, *events) -> None:
        """Redraw after a change; one call serves a batched update."""
        if self._fix_sorting():
            return  # setting `sorting` has redrawn the plot
        super()._update(*events)

    def _recolor(self) -> bool:
        if self.bars is None:
            return False
        self.bars.colors = self._label_colors(self._populated())
        return True

    def data(self) -> pd.DataFrame:
        """Compute the GNN proportions of the samples.

        Returns:
            One row per sample node, indexed by (sample set label, sample
            node id), and one column per sample set, labelled by the name
            of the set.

        Raises:
            ValueError: If there is no tree sequence or no sample set, or
                if two sample sets have the same name.
        """
        sample_sets = self._populated()
        labels = self._labels(sample_sets)
        if self.ts is None or not sample_sets:
            raise ValueError("A tree sequence and a sample set are needed")
        data = gnn_samples(self.ts, sample_sets)
        groups = [
            label
            for label, nodes in zip(labels, sample_sets.values(), strict=True)
            for _ in nodes
        ]
        data.columns = labels
        data.index = pd.MultiIndex.from_arrays(
            [groups, data.index], names=["sample set", "sample"]
        )
        return data

    def details(self, data: pd.DataFrame) -> pd.DataFrame:
        """Collect the individual of each sample for the hover tooltip.

        Args:
            data: The table returned by `data`.

        Returns:
            The individual id and name of each row of `data`. A node that
            belongs to no individual has id -1 and no name.
        """
        nodes = data.index.get_level_values("sample")
        individuals = self.ts.nodes_individual[nodes].tolist()
        return pd.DataFrame(
            {
                "individual": individuals,
                "name": [
                    self.individual_names.get(individual, "")
                    for individual in individuals
                ],
            },
            index=data.index,
        )

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        sample_sets = self._populated()
        self._labels(sample_sets)  # refuse equal names, whatever is drawn
        if self.ts is None or not sample_sets:
            self._show(None)
            return [pn.pane.Markdown(NO_PLOT_TEXT)]
        data = self.data()
        bars = StackedBar(
            data=data,
            details=self.details(data),
            colors=self._label_colors(sample_sets),
            sort_by=self.sorting or None,
            sort_order=self.sort_order,
            height=self.height,
            title=self.title,
            legend_position=self.legend_position,
        )
        self._show(bars)
        return [bars, pn.pane.Markdown(BAR_TEXT)]

    def _show(self, bars: StackedBar | None) -> None:
        """Make `bars` the bar widget of the drawing."""
        self.bars = bars
