"""Local trees of a tree sequence, one or several at a time."""

import ast

import numpy as np
import panel as pn
import param
import tskit
from panel.viewable import Viewer

from tseda.compute import sample_nodes, tree_index_at, tree_indices
from tseda.widgets import TreeView

from ._base import HasControls

OPTION_ERRORS = (ValueError, TypeError, AttributeError, KeyError, IndexError)
"""What `draw_svg` may raise for options typed by the user.

`tskit` does not say which exceptions unusual values lead to, so the plot
catches the ones it has been seen to raise.
"""

SINGLE_TREE_LOOK = {
    "width": 750,
    "height": 520,
    "symbol_size": 8,
    "y_axis": True,
    "x_axis": False,
    "y_ticks": True,
    "sites_mutations": True,
    "pack_unselected": False,
}
"""Appearance of one large tree."""

MANY_TREES_LOOK = {
    "width": 470,
    "height": 470,
    "symbol_size": 6,
    "y_axis": False,
    "x_axis": False,
    "y_ticks": False,
    "sites_mutations": False,
    "pack_unselected": True,
}
"""Appearance of several small trees."""

CAPTION = (
    "**Local trees** - the tree that covers the chosen position, or the "
    "chosen tree index, and the trees after it. Tracked samples have a "
    "black outline and highlighted samples a magenta outline."
)
NOTICE = (
    "**Enter a position or tree index that exists, and fewer trees if "
    "they do not fit.**"
)
SEARCH_BY = ["Position", "Tree Index"]
TREES_DOC = (
    "https://tskit.dev/tskit/docs/stable/python-api.html"
    "#tskit.TreeSequence.draw_svg"
)


def eval_options(options: str) -> dict:
    """Read a dictionary that a user typed.

    Args:
        options: Text of a Python dictionary literal.

    Returns:
        The dictionary.

    Raises:
        ValueError: If the text is not a literal.
        SyntaxError: If the text is not valid Python.

    Examples:
        >>> eval_options("{1: 'a'}")
        {1: 'a'}
    """
    return ast.literal_eval(options)


class TreePlot(HasControls, Viewer):
    """Draw local trees of a tree sequence, and move along the genome.

    The plot shows `num_trees` consecutive trees, starting at the tree
    that covers `position` or at `tree_index`. A slider and the buttons
    `prev` and `next` move along the sequence. Nodes are coloured by
    `colors`, the `tracked` samples are outlined in black and the
    `highlighted` nodes in magenta. The plot takes plain node ids; it does
    not know where they come from. It is made once and updated: assign to
    a parameter (or use `param.update` for several at once) and it draws
    again, whether in code or with the widgets of `controls`. Assign new
    dicts and lists to `colors`, `tracked` and `highlighted`; changing
    one in place does not redraw.

    Choosing `num_trees` also sets the size, symbol size and axes to a
    look that fits one tree or several; change them afterwards to
    override it. A position or tree index that does not exist, or trees
    that do not all fit, show a notice in place of the trees.

    Attributes:
        view: The `TreeView` widget that draws the trees.
        position_index_warning: Alert shown with the notice.
        advanced_warning: Alert shown when `node_labels` or
            `additional_options` cannot be used.
        slider: Slider that selects the position along the sequence.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> plot = TreePlot(ts=ts, colors={0: "red"})
        >>> plot.view.first, plot.view.count
        (0, 1)
    """

    ts = param.ClassSelector(
        class_=tskit.TreeSequence,
        default=None,
        doc="Tree sequence to draw trees from; nothing is drawn without.",
    )
    colors = param.Dict(
        default={}, doc="Fill colour of nodes, keyed by node id."
    )
    tracked = param.List(
        default=[],
        doc=(
            "Node ids of the tracked samples. They get a black outline "
            "and `pack_unselected` summarises the polytomies around the "
            "other samples."
        ),
    )
    highlighted = param.List(
        default=[],
        doc=(
            "Node ids to outline in magenta, on top of `tracked`. They "
            "are never hidden in a packed polytomy."
        ),
    )
    search_by = param.Selector(
        default="Position",
        objects=SEARCH_BY,
        doc="Which of `position` and `tree_index` the controls show.",
    )
    tree_index = param.Integer(
        default=0,
        doc=(
            "Get tree by zero-based index. If multiple trees are shown, "
            "this is the index of the first tree."
        ),
    )
    position = param.Integer(
        default=None,
        doc=(
            "Get tree at genome position (bp); `None` to use "
            "`tree_index`. If multiple trees are shown, this is the "
            "position of the first tree."
        ),
    )
    num_trees = param.Selector(
        label="Number of trees",
        default=1,
        objects=[1, 2, 3, 4, 5, 6],
        doc=(
            "Number of trees to display. The first tree represents the "
            "chosen position or tree index."
        ),
    )
    width = param.Integer(
        default=750, bounds=(1, None), doc="Width of the tree plot"
    )
    height = param.Integer(
        default=520, bounds=(1, None), doc="Height of the tree plot"
    )
    symbol_size = param.Number(default=8, bounds=(0, None), doc="Symbol size")
    y_axis = param.Boolean(
        default=True, label="Include y-axis", doc="Include y-axis"
    )
    y_ticks = param.Boolean(
        default=True, label="Include y-ticks", doc="Include y-ticks"
    )
    x_axis = param.Boolean(
        default=False, label="Include x-axis", doc="Include x-axis"
    )
    sites_mutations = param.Boolean(
        default=True,
        label="Include sites and mutations",
        doc="Include sites and mutations",
    )
    pack_unselected = param.Boolean(
        default=False,
        label="Pack unselected sample sets",
        doc=(
            "Pack unselected sample sets: large polytomies of untracked "
            "samples are summarised as a dotted line. Has no effect "
            "without `tracked`."
        ),
    )
    node_labels = param.String(
        default="{}",
        doc=(
            "Show custom labels for the nodes (specified by ID). Any "
            "nodes not present will not have a label. "
            "Example: {1: 'label1', 2: 'label2',...}"
        ),
    )
    additional_options = param.String(
        default="{}",
        doc=(
            "Add more options as specified by the documentation. Must be "
            "a valid dictionary. Example: {'title': 'My Tree',...}"
        ),
    )
    next = param.Action(
        lambda x: x.next_tree(), doc="Next tree", label="Next tree"
    )
    prev = param.Action(
        lambda x: x.prev_tree(), doc="Previous tree", label="Previous tree"
    )

    _watched = (
        "ts",
        "colors",
        "tracked",
        "highlighted",
        "position",
        "tree_index",
        "width",
        "height",
        "symbol_size",
        "y_axis",
        "y_ticks",
        "x_axis",
        "sites_mutations",
        "pack_unselected",
        "node_labels",
        "additional_options",
    )

    def __init__(self, **params):
        """Create the plot and draw the first tree."""
        super().__init__(**params)
        self.view = TreeView()
        self.slider = pn.widgets.IntSlider(name="Chromosome Position")
        self.position_index_warning = pn.pane.Alert(
            "The input for position or tree index is out of bounds for "
            "the specified number of trees.",
            alert_type="warning",
            visible=False,
        )
        self.advanced_warning = pn.pane.Alert(
            "The inputs for the advanced options are not valid.",
            alert_type="warning",
            visible=False,
        )
        self._trees = pn.Column(self.view)
        self._notice = pn.pane.Markdown(NOTICE, visible=False)
        self._highlight_note = pn.pane.Markdown("")
        self._layout = pn.Column(
            self._trees,
            self._notice,
            pn.pane.Markdown(CAPTION),
            self._highlight_note,
            self.slider,
            pn.Row(self.param.prev, self.param.next),
        )
        self._pack_widget = pn.widgets.Checkbox.from_param(
            self.param.pack_unselected
        )
        self._search_card = self._make_search_card()
        self._advanced_card = self._make_advanced_card()
        self._controls = self._make_controls()
        self.param.watch(self._cap_controls, "controls_max_width")
        self.param.watch(self._remake_controls, "controls_layout")
        self._breakpoints = np.zeros(0)
        self._breakpoints_of: tskit.TreeSequence | None = None
        self._presetting = False
        # Set while the code, not the user, moves the slider.
        self._moving_slider = False
        self.param.watch(self._show, list(self._watched))
        self.param.watch(self._apply_look, "num_trees")
        self.param.watch(self._switch_search, "search_by")
        self.slider.param.watch(self._on_slider, "value_throttled")
        self._show()

    # Controls

    @property
    def controls(self) -> pn.Column | pn.FlexBox:
        """The widgets of the options, in two cards, with their warnings.

        The cards are `controls[0]` (how to find the first tree and the
        size) and `controls[2]` (the advanced options); the same widgets
        are returned each time, until `controls_layout` changes; a change
        of `controls_max_width` changes the largest width of the vertical
        controls in place. The cards size their own widgets, so
        `controls_widget_width` does not apply.
        """
        return self._controls

    def _make_controls(self) -> pn.Column | pn.FlexBox:
        """Put the two cards and their warnings in the chosen layout.

        Vertically they are a column with the largest width; horizontally
        a row that wraps, so the cards sit side by side when there is room.
        """
        parts = (
            self._search_card,
            self.position_index_warning,
            self._advanced_card,
            self.advanced_warning,
        )
        if self.controls_layout == "horizontal":
            return pn.FlexBox(*parts, flex_wrap="wrap", gap="0 10px", margin=0)
        return pn.Column(*parts, max_width=self.controls_max_width)

    def _cap_controls(self, event) -> None:
        """Give vertical controls their new largest width, in place.

        Controls that are already shown keep up with the change. Horizontal
        controls have no cap; they are made again, with the cap, when the
        layout goes back to vertical.
        """
        if self.controls_layout == "vertical":
            self._controls.max_width = event.new

    def _remake_controls(self, event) -> None:
        """Lay the controls out again after a change of the layout."""
        self._controls = self._make_controls()

    def _make_search_card(self) -> pn.Card:
        card = pn.Card(title="Tree plotting options", collapsed=False)
        card[:] = self._search_fields()
        return card

    def _search_fields(self) -> list:
        """Return the widgets of the first card for the search method."""
        search_by = pn.widgets.ToggleGroup.from_param(
            self.param.search_by,
            name="Search By",
            behavior="radio",
            button_type="primary",
        )
        field = (
            self.param.tree_index
            if self.search_by == "Tree Index"
            else self.param.position
        )
        return [search_by, field, self.param.width, self.param.height]

    def _make_advanced_card(self) -> pn.Card:
        doc_link = (
            f"<b>See the <a href={TREES_DOC}>tskit documentation</a> for "
            "more information about these plotting options.</b>"
        )
        return pn.Card(
            pn.pane.HTML(doc_link),
            self.param.num_trees,
            self.param.x_axis,
            self.param.y_axis,
            self.param.y_ticks,
            self.param.sites_mutations,
            self._pack_widget,
            self.param.symbol_size,
            self.param.node_labels,
            self.param.additional_options,
            collapsed=True,
            title="Advanced plotting options",
        )

    def _switch_search(self, event) -> None:
        """Show the field of the new search method.

        Searching by tree index starts from the tree that is shown now.
        """
        if event.new == "Tree Index":
            self._use_tree_index()
        self._search_card[:] = self._search_fields()

    # Moving along the sequence

    def _prepare_ts(self) -> None:
        """Read what depends on the tree sequence when it has changed."""
        if self.ts is self._breakpoints_of:
            return
        self._breakpoints_of = self.ts
        if self.ts is None:
            self._breakpoints = np.zeros(0)
            return
        self._breakpoints = np.asarray(self.ts.breakpoints(as_array=True))
        self.slider.end = int(self.ts.sequence_length - 1)

    def _first_tree(self) -> int:
        """Return the index of the first tree to show.

        Raises:
            ValueError: If `position` is outside the sequence.
        """
        if self.position is not None and self.ts is not None:
            return tree_index_at(self.ts, self.position, self._breakpoints)
        return int(self.tree_index)

    def _current_first(self) -> int:
        """Return the first tree shown, or `tree_index` if there is none.

        The fallback lets the buttons and the search switch leave a
        position that does not exist.
        """
        try:
            return self._first_tree()
        except ValueError:
            return int(self.tree_index)

    def _use_tree_index(self) -> None:
        """Search by tree index from the tree that is shown now."""
        if self.position is not None:
            self.param.update(position=None, tree_index=self._current_first())

    def _go_to(self, index: int) -> None:
        """Show the trees from `index` on, as near as they all fit."""
        if self.ts is None:
            return
        last_first = self.ts.num_trees - int(self.num_trees)
        index = max(0, min(last_first, index))
        self.param.update(position=None, tree_index=index)

    def next_tree(self) -> None:
        """Show the next tree."""
        self._go_to(self._current_first() + 1)

    def prev_tree(self) -> None:
        """Show the previous tree."""
        self._go_to(self._current_first() - 1)

    def _on_slider(self, event) -> None:
        """Show the tree at the slider position, after it is released."""
        # Panel 1.12 and later also update `value_throttled` when the code
        # sets `value`; only a slider that the user released shows a tree.
        if self.ts is None or self._moving_slider:
            return
        self._prepare_ts()
        self._go_to(tree_index_at(self.ts, event.new, self._breakpoints))
        # The tree shown can differ from the one asked for (when the
        # trees must all fit) without any control changing.
        self._follow_slider(self._first_tree())

    def _follow_slider(self, first: int) -> None:
        """Move the slider to the first tree shown, if it is elsewhere."""
        assert self.ts is not None
        slider_tree = tree_index_at(
            self.ts, self.slider.value, self._breakpoints
        )
        if slider_tree != first:
            self._moving_slider = True
            try:
                self.slider.value = int(self._breakpoints[first])
            finally:
                self._moving_slider = False

    # Drawing

    def _apply_look(self, event) -> None:
        """Choose the appearance that fits one tree or several."""
        look = MANY_TREES_LOOK if int(event.new) > 1 else SINGLE_TREE_LOOK
        self._presetting = True
        try:
            self.param.update(**look)
        finally:
            self._presetting = False
        self._show()

    def _parse_options(self) -> tuple[dict, dict]:
        """Read the node labels and the extra options typed by the user.

        Returns:
            The node labels and the extra options; both empty, with the
            warning shown, if either cannot be read.
        """
        try:
            node_labels = eval_options(self.node_labels or "{}")
            extra_options = eval_options(self.additional_options or "{}")
            if not isinstance(node_labels, dict) or not isinstance(
                extra_options, dict
            ):
                raise ValueError("options must be dictionaries")
        except (ValueError, SyntaxError, TypeError):
            self.advanced_warning.visible = True
            return {}, {}
        self.advanced_warning.visible = False
        return node_labels, extra_options

    def _show_highlight_note(self, count: int) -> None:
        """Say how many samples are highlighted."""
        if count:
            noun = "sample has" if count == 1 else "samples have"
            self._highlight_note.object = (
                f"{count} highlighted {noun} a magenta outline."
            )
        else:
            self._highlight_note.object = "No samples are highlighted."

    def _show(self, *events) -> None:
        """Show the trees that the parameters ask for.

        A position or tree index that does not exist shows a warning in
        place of the trees.
        """
        if self._presetting:
            return
        self._prepare_ts()
        ts = self.ts
        highlighted = [int(node) for node in self.highlighted]
        if ts is None:
            self.view.ts = None
            self._show_highlight_note(0)
            self._set_notice(False)
            return
        self._show_highlight_note(len(sample_nodes(ts, highlighted)))
        count = int(self.num_trees)
        try:
            first = self._first_tree()
            tree_indices(ts, first, count)
        except ValueError:
            self._set_notice(True)
            return
        self._set_notice(False)
        tracked = [int(node) for node in self.tracked]
        self._pack_widget.disabled = not tracked
        node_labels, extra_options = self._parse_options()
        settings = {
            "ts": ts,
            "first": first,
            "count": count,
            "colors": dict(self.colors),
            "tracked": tracked,
            "highlighted": highlighted,
            "node_labels": node_labels,
            "extra_options": extra_options,
            "width": self.width,
            "height": self.height,
            "symbol_size": self.symbol_size,
            "y_axis": self.y_axis,
            "y_ticks": self.y_ticks,
            "x_axis": self.x_axis,
            "sites_mutations": self.sites_mutations,
            "pack_unselected": self.pack_unselected,
        }
        try:
            self.view.param.update(**settings)
        except OPTION_ERRORS:
            # tskit rejected the user's options: draw without them.
            self.advanced_warning.visible = True
            settings.update(node_labels={}, extra_options={})
            self.view.param.update(**settings)
        self._follow_slider(first)

    def _set_notice(self, missing: bool) -> None:
        """Show the notice in place of the trees, or the trees."""
        self.position_index_warning.visible = missing
        self._notice.visible = missing
        self._trees.visible = not missing

    def __panel__(self) -> pn.Column:
        """Return the trees, the caption, the slider and the buttons."""
        return self._layout
