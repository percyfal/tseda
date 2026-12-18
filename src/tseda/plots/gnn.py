"""Genealogical nearest neighbours (GNN) of samples and haplotypes."""

import pandas as pd
import panel as pn
import param
import tskit
from bokeh.models import DataRange1d
from panel.viewable import Viewer

from tseda.compute import gnn_haplotypes, gnn_samples, windows_from_size
from tseda.widgets import StackedArea, StackedBar

from ._checks import check_unique_names

NO_PLOT_TEXT = "**Give a sample set to see this plot.**"
NO_HAPLOTYPE_TEXT = "**Give a sample set and a node to see this plot.**"


class _GNNPlot(Viewer):
    """What the two GNN plots have in common.

    Holds the tree sequence, the sample sets with their names and colours,
    and redraws the plot when one of them, or an option of the subclass,
    changes. A subclass names its options in `_watched` and makes the
    contents of the plot in `_build`.
    """

    # The parameters that redraw the plot. One watcher serves them all, so
    # that a batched `param.update` redraws once.
    _watched = ("ts", "sample_sets", "names", "colors")

    ts = param.ClassSelector(
        class_=tskit.TreeSequence,
        default=None,
        doc="The tree sequence to analyse.",
    )
    sample_sets = param.Dict(
        default={},
        doc=(
            "Sample set key mapped to the list of its sample node ids; "
            "the plot shows these sets, in this order. The sets must not "
            "overlap, and a set without nodes is left out. Assigning the "
            "same sets in another order does not redraw (a dict equals "
            "another with the same items); call "
            "`param.trigger('sample_sets')` for that."
        ),
    )
    names = param.Dict(
        default={},
        doc=(
            "Sample set key mapped to its name, which labels the set. "
            "A key without a name is labelled by the key itself. The sets "
            "that are plotted must have different names; the plot raises "
            "`ValueError` otherwise."
        ),
    )
    colors = param.Dict(
        default={},
        doc=(
            "Mapping from sample set name to colour. Names without an "
            "entry get a colour from a default palette."
        ),
    )

    def __init__(self, **params):
        """Create the plot and draw it."""
        super().__init__(**params)
        self._layout = pn.Column(sizing_mode="stretch_width")
        self._setup()
        self.param.watch(self._update, list(self._watched))
        self._redraw()

    def _setup(self) -> None:
        """Make what a subclass needs before the first drawing."""

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        raise NotImplementedError

    def _redraw(self) -> None:
        self._layout[:] = self._build()

    def _update(self, *events) -> None:
        """Redraw after a change; one call serves a batched update."""
        self._redraw()

    def _populated(self) -> dict:
        """Return the sample sets that have nodes."""
        return {key: nodes for key, nodes in self.sample_sets.items() if nodes}

    def _name_of(self, key) -> str:
        return self.names.get(key, str(key))

    def _labels(self, sample_sets: dict) -> list[str]:
        """Return the name of each sample set, which labels it.

        Raises:
            ValueError: If two sample sets have the same name.
        """
        names = [self._name_of(key) for key in sample_sets]
        check_unique_names(list(sample_sets), names)
        return names

    def _label_colors(self, sample_sets: dict) -> dict[str, str]:
        """Return the colour of each label, if `colors` has one."""
        return {
            label: self.colors[label]
            for label in self._labels(sample_sets)
            if label in self.colors
        }

    def __panel__(self) -> pn.Column:
        """Return the layout that Panel displays for this plot."""
        return self._layout


class GNNHaplotypePlot(_GNNPlot):
    """Plot the GNN of haplotypes along the genome.

    Shows one area plot for each node in `nodes`, for example the two
    nodes of a diploid individual. The plot gives, for windows of
    `window_size`, the proportion of the nearest neighbours of the node in
    each sample set. The plot is made once and updated: assign to a
    parameter (or use `param.update` for several at once) and it redraws,
    whether the parameter is changed in code or with the widgets of
    `controls`. Assign a new dict to `sample_sets`, `names` or `colors`,
    and a new list to `nodes`; changing one in place does not redraw.

    Attributes:
        areas: The `StackedArea` widget of each node of the drawing, in the
            order of `nodes`; empty if nothing is drawn.

    Examples:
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

    _watched = (*_GNNPlot._watched, "nodes", "window_size", "link_x_axes")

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

    @property
    def controls(self) -> pn.Param:
        """The widgets of the options: window size and linked axes."""
        return pn.Param(
            self,
            parameters=["window_size", "link_x_axes"],
            show_name=False,
            margin=0,
            sizing_mode="stretch_width",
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


class GNNBarPlot(_GNNPlot):
    """Plot the GNN of every sample as stacked bars, grouped by sample set.

    Each bar is a sample node and its segments are the proportions of its
    nearest neighbours in each sample set. The bars are grouped by the
    sample set of the node, and can be sorted by the proportion of one set.
    The plot is updated as described for `GNNHaplotypePlot`.

    Attributes:
        bars: The `StackedBar` widget of the drawing, or None if nothing is
            drawn. It is a new widget at each redraw; watch this parameter
            to follow it, for example to link its `highlighted` bars to
            another plot.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> plot = GNNBarPlot(ts=ts, sample_sets={"a": [0, 1], "b": [2, 3]})
        >>> plot.data().shape
        (4, 2)
        >>> plot.param.sorting.objects
        ['', 'a', 'b']
    """

    _watched = (
        *_GNNPlot._watched,
        "individual_names",
        "sorting",
        "sort_order",
    )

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
        return pn.Column(
            self.param.sorting,
            sort_order,
            margin=0,
            sizing_mode="stretch_width",
        )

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
        self._redraw()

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
        )
        self._show(bars)
        return [bars]

    def _show(self, bars: StackedBar | None) -> None:
        """Make `bars` the bar widget of the drawing."""
        self.bars = bars
