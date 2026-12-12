"""Widget that draws local trees of a tree sequence."""

import panel as pn
import param
import tskit
from panel.viewable import Viewer

from tseda.compute import node_css, sample_nodes, tree_indices


class TreeView(Viewer):
    """Draw one or more consecutive local trees as SVG.

    The widget draws what it is given with `tskit.Tree.draw_svg`: it
    does not know about the datastore or about sample sets. Colours and
    outlines are plain node ids mapped to values, see `tseda.compute.
    node_css`. One tree is shown with a heading; several are shown in
    rows of two, each in its own accordion.

    Assign new objects to `colors`, `tracked`, `highlighted`,
    `node_labels` or `extra_options` to update the plot; changing them
    in place does not trigger a redraw. To change `first` and `count`
    together, use `widget.param.update(first=..., count=...)`, as
    setting them one at a time can pass through a combination that does
    not exist and raise.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> widget = TreeView(ts=ts, colors={0: "red"})
        >>> "fill: red" in widget.tree_svg(0)
        True
    """

    ts = param.ClassSelector(
        class_=tskit.TreeSequence,
        default=None,
        doc="Tree sequence to draw trees from.",
    )
    first = param.Integer(
        default=0, bounds=(0, None), doc="Index of the first tree to draw."
    )
    count = param.Integer(
        default=1, bounds=(1, None), doc="Number of consecutive trees."
    )
    colors = param.Dict(
        default={}, doc="Fill colour of nodes, keyed by node id."
    )
    tracked = param.List(
        default=[],
        doc=(
            "Node ids of the tracked samples. They get a black outline, "
            "and `pack_unselected` summarises the polytomies around "
            "the other samples."
        ),
    )
    highlighted = param.List(
        default=[],
        doc=(
            "Node ids to outline in magenta, on top of `tracked`. They are "
            "never hidden in a packed polytomy."
        ),
    )
    node_labels = param.Dict(
        default={},
        doc=(
            "Label of nodes, keyed by node id. Nodes without an entry "
            "have no label."
        ),
    )
    extra_options = param.Dict(
        default={},
        doc=(
            "More keyword arguments for `Tree.draw_svg`. They take "
            "precedence over the options set by the other parameters."
        ),
    )
    width = param.Integer(default=750, bounds=(1, None), doc="Tree width")
    height = param.Integer(default=520, bounds=(1, None), doc="Tree height")
    symbol_size = param.Number(default=8, bounds=(0, None), doc="Node size")
    y_axis = param.Boolean(default=True, doc="Draw the time axis")
    y_ticks = param.Boolean(default=True, doc="Draw ticks on the time axis")
    x_axis = param.Boolean(default=False, doc="Draw the position axis")
    sites_mutations = param.Boolean(
        default=True, doc="Draw sites and mutations"
    )
    pack_unselected = param.Boolean(
        default=False,
        doc=(
            "Summarise large polytomies of untracked samples as a "
            "dotted line. Has no effect without `tracked`."
        ),
    )

    def __init__(self, **params):
        """Create the widget and draw the initial trees."""
        super().__init__(**params)
        self._column = pn.Column(sizing_mode="stretch_width")
        self._redraw()

    @param.depends(
        "ts",
        "first",
        "count",
        "colors",
        "tracked",
        "highlighted",
        "node_labels",
        "extra_options",
        "width",
        "height",
        "symbol_size",
        "y_axis",
        "y_ticks",
        "x_axis",
        "sites_mutations",
        "pack_unselected",
        watch=True,
    )
    def _update(self) -> None:
        self._redraw()

    def _redraw(self) -> None:
        """Replace the drawn trees; keep the old ones if drawing fails."""
        self._column[:] = self._layout()

    def _layout(self) -> list:
        """Lay out the trees, one pane per tree, two to a row."""
        if self.ts is None:
            return []
        indices = tree_indices(self.ts, self.first, self.count)
        panes = [self._tree_pane(index) for index in indices]
        if self.count == 1:
            return panes
        return [pn.Row(*panes[i : i + 2]) for i in range(0, len(panes), 2)]

    def _tree_pane(self, index: int) -> pn.viewable.Viewable:
        """Return the heading and drawing of one tree."""
        tree = self._tracked_tree(index)
        left, right = tree.interval
        title = f"Tree index {index} ({_interval_text(left, right)})"
        drawing = pn.pane.HTML(self._draw(tree))
        if self.count == 1:
            heading = pn.pane.HTML(
                f"<h2>{title}</h2>", sizing_mode="stretch_width"
            )
            return pn.Column(heading, drawing)
        return pn.Accordion(pn.Column(drawing, name=title), active=[0])

    def _drawn_samples(self) -> list[int]:
        """Return the samples that `tskit` must keep out of packed polytomies.

        These are the tracked samples and the highlighted nodes that are
        samples: a highlighted sample is always drawn, also when it is not
        tracked. Other highlighted nodes are only styled, as `tskit` rejects
        them as tracked samples.
        """
        assert self.ts is not None
        highlighted: list[int] = self.highlighted
        return sample_nodes(self.ts, [*self._tracked_nodes(), *highlighted])

    def _tracked_nodes(self) -> list[int]:
        """Return `tracked` as a list of plain integers."""
        nodes: list[int] = self.tracked
        return [int(node) for node in nodes]

    def _tracked_tree(self, index: int) -> tskit.Tree:
        """Return tree `index` with the tracked samples set."""
        if self.ts is None:
            raise ValueError("TreeView needs a tree sequence")
        if not 0 <= index < self.ts.num_trees:
            raise ValueError(
                f"tree {index} does not exist: the tree sequence has "
                f"{self.ts.num_trees} tree(s)"
            )
        return self.ts.at_index(index, tracked_samples=self._drawn_samples())

    def tree_svg(self, index: int) -> str:
        """Draw one tree.

        Args:
            index: Index of the tree in `ts`.

        Returns:
            The tree as an SVG string.

        Raises:
            ValueError: If there is no `ts` or no tree with this index.
            TypeError: If `Tree.draw_svg` rejects the options. `tskit` does
                not document what else it may raise for unusual values
                of `extra_options`.
        """
        return self._draw(self._tracked_tree(index))

    def _draw(self, tree: tskit.Tree) -> str:
        """Draw a tree that has the tracked samples set."""
        tracked = self._tracked_nodes()
        options = {
            "size": (self.width, self.height),
            "symbol_size": self.symbol_size,
            "y_axis": bool(self.y_axis),
            "y_ticks": None if bool(self.y_ticks) else {},
            "x_axis": bool(self.x_axis),
            "omit_sites": not bool(self.sites_mutations),
            "node_labels": dict(self.node_labels),
            "pack_untracked_polytomies": bool(self.pack_unselected)
            and bool(tracked),
            "style": node_css(self.colors, tracked, self.highlighted),
        }
        options.update(self.extra_options)
        return str(tree.draw_svg(**options))

    def __panel__(self) -> pn.Column:
        """Return the column that Panel displays for this widget."""
        return self._column


def _interval_text(left: float, right: float) -> str:
    """Describe the span of a tree for a heading.

    Whole-number boundaries give the first and last position of the tree.
    Other boundaries give the half-open interval, since the last position
    would be misleading.
    """
    if left == int(left) and right == int(right):
        return f"position {int(left)} - {int(right) - 1}"
    return f"position [{left:g}, {right:g})"
