"""Tree page structure.

This is a module to plot local trees.

TODO:
- fix bounds of position / treeid parameters
"""

import ast

import holoviews as hv
import numpy as np
import panel as pn
import param

from tseda import config
from tseda.compute import sample_nodes, tree_index_at, tree_indices
from tseda.widgets import TreeView

from .core import View

hv.extension("bokeh")


def eval_options(options: str) -> dict:
    """Converts the option string to a dictionary.

    Args:
    options (str): The options inputted by the user.

    Returns:
    dict: A dictionary containing the options.
    """
    return ast.literal_eval(options)


def node_colors(datastore) -> dict:
    """Return the colour of every sample node, by its sample set.

    Args:
        datastore: The application data store.

    Returns:
        dict: Sample node id mapped to the colour of its sample set. Nodes
        of an individual whose sample set is not in the sample sets table
        have no entry and keep the default fill.
    """
    inds = datastore.individuals_table.data.rx.value
    palette = datastore.sample_sets_table.data.rx.value.color
    colors = {}
    for sample_set_id, nodes in zip(inds.sample_set_id, inds.nodes):
        if sample_set_id not in palette.index:
            continue  # e.g. an individual without a population (-1)
        for node in nodes:
            colors[int(node)] = palette[sample_set_id]
    return colors


def selected_nodes(datastore) -> list:
    """Return the sample nodes of the selected individuals.

    Args:
        datastore: The application data store.

    Returns:
        list: Sample node ids, to be tracked in the trees.
    """
    inds = datastore.individuals_table.data.rx.value
    chosen = inds.loc[inds.selected]
    return [int(node) for nodes in chosen.nodes for node in nodes]


OPTION_ERRORS = (ValueError, TypeError, AttributeError, KeyError, IndexError)
"""What `draw_svg` may raise for options typed by the user.

`tskit` does not say which exceptions unusual values lead to, so the page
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


class Tree(View):
    """This class represents a panel component for visualizing tskit trees.

    Attributes:
        search_by (pn.widgets.ToggleGroup): Select the method for searching
        for trees.
        tree_index (param.Integer): Get tree by zero-based index.
        position (param.Integer): Get tree at genome position (bp).
        position_index_warning (pn.pane.Alert): Warning message displayed
        when position or tree index is invalid.
        width (param.Integer): Width of the tree plot.
        height (param.Integer): Height of the tree plot.
        num_trees (pn.widgets.Select): Select the number of trees to display.
        y_axis (pn.widgets.Checkbox): Toggle to include y-axis in the plot.
        y_ticks (pn.widgets.Checkbox): Toggle to include y-axis ticks in the
        plot.
        x_axis (pn.widgets.Checkbox): Toggle to include x-axis in the plot.
        sites_mutations (pn.widgets.Checkbox): Toggle to include sites and
        mutations
        in the plot.
        pack_unselected (pn.widgets.Checkbox): Toggle to pack unselected
        sample sets
        in the plot.
        options_doc (pn.widgets.TooltipIcon): Tooltip explaining advanced
        options.
        symbol_size (param.Number): Size of the symbols representing tree
        nodes.
        node_labels (param.String): Dictionary specifying custom labels for
        tree nodes.
        additional_options (param.String): Dictionary specifying additional
        plot options.
        advanced_warning (pn.pane.Alert): Warning message displayed when
        advanced options
        are invalid.
        next (param.Action): Action triggered by the "Next tree" button.
        prev (param.Action): Action triggered by the "Previous tree" button.
        slider (pn.widgets.IntSlider): Slider for selecting chromosome
        position.

    The class is the controller of a `TreeView`: it holds the controls,
    and when one changes it works out which trees to show, with which
    colours, and gives them to the view. Nothing changes state while the
    page is being laid out.

    Methods:
        __init__(self, **params): Creates the view and shows the first
        tree.
        next_tree(self): Shows the next tree.
        prev_tree(self): Shows the previous tree.
        advanced_options(self): Defines the layout for the advanced options
        in the sidebar.
        __panel__(self): Defines the layout of the main content on the page.
        update_sidebar(self): Created the sidebar based on the chosen search
        method.
        sidebar(self): Calls the update_sidebar method whenever chosen search
        method changes.
    """

    search_by = pn.widgets.ToggleGroup(
        name="Search By",
        options=["Position", "Tree Index"],
        behavior="radio",
        button_type="primary",
    )

    tree_index = param.Integer(
        default=0,
        doc="""Get tree by zero-based index. If multiple trees are
        shown, this is the index of the first tree.""",
    )
    position = param.Integer(
        default=None,
        doc="""Get tree at genome position (bp). If multiple trees are
        shown, this is the position of the first tree.""",
    )

    position_index_warning = pn.pane.Alert(
        """The input for position or tree index is
        out of bounds for the specified number
        of trees.""",
        alert_type="warning",
        visible=False,
    )

    width = param.Integer(
        default=750, bounds=(1, None), doc="Width of the tree plot"
    )
    height = param.Integer(
        default=520, bounds=(1, None), doc="Height of the tree plot"
    )

    num_trees = pn.widgets.Select(
        name="Number of trees",
        options=[1, 2, 3, 4, 5, 6],
        value=1,
        description="""Select the number of trees to display. The first tree
        will represent your selected chromosome position or tree index.""",
    )

    y_axis = pn.widgets.Checkbox(name="Include y-axis", value=True)
    y_ticks = pn.widgets.Checkbox(name="Include y-ticks", value=True)
    x_axis = pn.widgets.Checkbox(name="Include x-axis", value=False)
    sites_mutations = pn.widgets.Checkbox(
        name="Include sites and mutations", value=True
    )
    pack_unselected = pn.widgets.Checkbox(
        name="Pack unselected sample sets", value=False, width=197
    )
    options_doc = pn.widgets.TooltipIcon(
        value=(
            """Select various elements to include in your graph.
            Pack unselected sample sets: Selecting this option
            will allow large polytomies involving unselected
            samples to be summarised as a dotted line. Selection
            of samples and sample sets can be done on the
            Individuals page."""
        ),
    )

    symbol_size = param.Number(default=8, bounds=(0, None), doc="Symbol size")

    node_labels = param.String(
        default="{}",
        doc=(
            """Show custom labels for the nodes (specified by ID).
            Any nodes not present will not have a label.
            Example: {1: 'label1', 2: 'label2',...}"""
        ),
    )
    additional_options = param.String(
        default="{}",
        doc=(
            """Add more options as specified by the documentation.
            Must be a valid dictionary.
            Example: {'title': 'My Tree',...}"""
        ),
    )

    advanced_warning = pn.pane.Alert(
        "The inputs for the advanced options are not valid.",
        alert_type="warning",
        visible=False,
    )

    next = param.Action(
        lambda x: x.next_tree(), doc="Next tree", label="Next tree"
    )
    prev = param.Action(
        lambda x: x.prev_tree(), doc="Previous tree", label="Previous tree"
    )
    clear = param.Action(
        lambda x: x.clear_highlighted(),
        doc="Remove the highlight of all samples",
        label="Clear highlight",
    )

    slider = pn.widgets.IntSlider(name="Chromosome Position")

    def __init__(self, **params):
        super().__init__(**params)
        self._own_widgets()
        ts = self.datastore.tsm.ts
        self._breakpoints: np.ndarray = np.asarray(
            ts.breakpoints(as_array=True)
        )
        self.slider.end = int(ts.sequence_length - 1)
        self.view = TreeView()
        self._trees = pn.Column(self.view)
        self._notice = pn.pane.Markdown(
            "**Enter a position or tree index that exists, and fewer trees "
            "if they do not fit.**",
            visible=False,
        )
        self._highlight_note = pn.pane.Markdown("")
        self._presetting = False
        # The app builds every page at start-up. Drawing waits until the
        # page is shown for the first time (see `__panel__`).
        self._shown = False
        self._watch_controls()

    def _own_widgets(self) -> None:
        """Give this page its own copy of the controls.

        The controls are defined on the class, so every page object would
        share them. `search_by` stays shared: the sidebar is wired to it.
        """
        for name in (
            "num_trees",
            "y_axis",
            "y_ticks",
            "x_axis",
            "sites_mutations",
            "pack_unselected",
            "slider",
            "position_index_warning",
            "advanced_warning",
        ):
            setattr(self, name, getattr(self, name).clone())

    def _watch_controls(self) -> None:
        """Show the trees again when a control changes."""
        self.param.watch(
            self._show,
            [
                "position",
                "tree_index",
                "width",
                "height",
                "symbol_size",
                "node_labels",
                "additional_options",
            ],
        )
        for widget in (
            self.y_axis,
            self.y_ticks,
            self.x_axis,
            self.sites_mutations,
            self.pack_unselected,
        ):
            widget.param.watch(self._show, "value")
        self.num_trees.param.watch(self._apply_look, "value")
        self.slider.param.watch(self._on_slider, "value_throttled")

    def _first_tree(self) -> int:
        """Return the index of the first tree to show.

        Raises:
            ValueError: If `position` is outside the sequence.
        """
        if self.position is not None:
            return tree_index_at(
                self.datastore.tsm.ts, self.position, self._breakpoints
            )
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
        last_first = self.datastore.tsm.ts.num_trees - int(
            self.num_trees.value
        )
        index = max(0, min(last_first, index))
        self.param.update(position=None, tree_index=index)

    def next_tree(self):
        """Shows the next tree."""
        self._go_to(self._current_first() + 1)

    def prev_tree(self):
        """Shows the previous tree."""
        self._go_to(self._current_first() - 1)

    def _on_slider(self, event) -> None:
        """Show the tree at the slider position, after it is released."""
        ts = self.datastore.tsm.ts
        self._go_to(tree_index_at(ts, event.new, self._breakpoints))
        # The tree shown can differ from the one asked for (when the
        # trees must all fit) without any control changing.
        self._follow_slider(self._first_tree())

    def _follow_slider(self, first: int) -> None:
        """Move the slider to the first tree shown, if it is elsewhere."""
        ts = self.datastore.tsm.ts
        slider_tree = tree_index_at(ts, self.slider.value, self._breakpoints)
        if slider_tree != first:
            self.slider.value = int(self._breakpoints[first])

    def _apply_look(self, event) -> None:
        """Choose the appearance that fits one tree or several."""
        look = MANY_TREES_LOOK if int(event.new) > 1 else SINGLE_TREE_LOOK
        self._presetting = True
        try:
            self.param.update(
                width=look["width"],
                height=look["height"],
                symbol_size=look["symbol_size"],
            )
            self.y_axis.value = look["y_axis"]
            self.x_axis.value = look["x_axis"]
            self.y_ticks.value = look["y_ticks"]
            self.sites_mutations.value = look["sites_mutations"]
            self.pack_unselected.value = look["pack_unselected"]
        finally:
            self._presetting = False
        self._show()

    def _parse_options(self) -> tuple[dict, dict]:
        """Read the node labels and the extra options typed by the user.

        Returns:
            tuple[dict, dict]: The node labels and the extra options; both
            empty, with the warning shown, if either cannot be read.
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

    def _highlighted_nodes(self) -> list:
        """Return the nodes of the shared highlight, to outline in magenta."""
        if self.highlight is None:
            return []
        return [int(node) for node in self.highlight.nodes()]

    def clear_highlighted(self) -> None:
        """Remove the highlight, here and on the pages that share it."""
        if self.highlight is not None:
            self.highlight.set([])
        self._show()

    def _show_highlight_note(self, count: int) -> None:
        """Say how many samples are highlighted and where to highlight."""
        if count:
            noun = "sample has" if count == 1 else "samples have"
            self._highlight_note.object = (
                f"{count} highlighted {noun} a magenta outline. "
                "Highlight individuals by brushing on the map or the bars of "
                "the iGNN page."
            )
        else:
            self._highlight_note.object = (
                "No samples are highlighted. Highlight individuals by "
                "brushing on the map or the bars of the iGNN page."
            )

    def _show(self, *events) -> None:
        """Show the trees that the controls ask for.

        A position or tree index that does not exist shows a warning in
        place of the trees.
        """
        if self._presetting or not self._shown:
            return
        ts = self.datastore.tsm.ts
        highlighted = self._highlighted_nodes()
        self._show_highlight_note(len(sample_nodes(ts, highlighted)))
        count = int(self.num_trees.value)
        try:
            first = self._first_tree()
            tree_indices(ts, first, count)
        except ValueError:
            self.position_index_warning.visible = True
            self._notice.visible = True
            self._trees.visible = False
            return
        self.position_index_warning.visible = False
        self._notice.visible = False
        self._trees.visible = True
        tracked = selected_nodes(self.datastore)
        self.pack_unselected.disabled = not tracked
        node_labels, extra_options = self._parse_options()
        settings = {
            "ts": ts,
            "first": first,
            "count": count,
            "colors": node_colors(self.datastore),
            "tracked": tracked,
            "highlighted": highlighted,
            "node_labels": node_labels,
            "extra_options": extra_options,
            "width": self.width,
            "height": self.height,
            "symbol_size": self.symbol_size,
            "y_axis": self.y_axis.value,
            "y_ticks": self.y_ticks.value,
            "x_axis": self.x_axis.value,
            "sites_mutations": self.sites_mutations.value,
            "pack_unselected": self.pack_unselected.value,
        }
        try:
            self.view.param.update(**settings)
        except OPTION_ERRORS:
            # tskit rejected the user's options: draw without them.
            self.advanced_warning.visible = True
            settings.update(node_labels={}, extra_options={})
            self.view.param.update(**settings)
        self._follow_slider(first)

    def advanced_options(self):
        """Defined the content of the advanced options card in the sidebar."""
        doc_link = (
            "https://tskit.dev/tskit/docs/"
            "stable/python-api.html#tskit.TreeSequence.draw_svg"
        )
        sidebar_content = pn.Column(
            pn.Card(
                pn.pane.HTML(
                    f"""<b>See the <a
                    href={doc_link}>
                    tskit documentation</a> for more information
                    about these plotting options.<b>"""
                ),
                self.num_trees,
                pn.Row(pn.pane.HTML("Options", width=30), self.options_doc),
                self.x_axis,
                self.y_axis,
                self.y_ticks,
                self.sites_mutations,
                self.pack_unselected,
                self.param.symbol_size,
                self.param.node_labels,
                self.param.additional_options,
                collapsed=True,
                title="Advanced plotting options",
                header_background=config.SIDEBAR_BACKGROUND,
                active_header_background=config.SIDEBAR_BACKGROUND,
                styles=config.VCARD_STYLE,
            ),
            self.advanced_warning,
        )
        return sidebar_content

    def __panel__(self) -> pn.Column:
        """Returns the main content of the Trees page.

        Returns:
            pn.Column: The trees, or a notice if the position or tree
            index does not exist, with the slider and the navigation
            buttons. The trees are drawn, or drawn again, each time the
            page is shown, so they follow what changed meanwhile.
        """
        self._shown = True
        self._show()
        return pn.Column(
            self._trees,
            self._notice,
            pn.pane.Markdown(
                """**Tree plot** - Lorem Ipsum...
            Selected samples are marked with a black outline."""
            ),
            self._highlight_note,
            self.slider,
            pn.Row(
                self.param.prev,
                self.param.next,
            ),
        )

    def update_sidebar(self) -> pn.Column:
        """Renders the content of the sidebar based on searchBy value.

        Returns:
            pn.Column: The sidebar content.
        """
        if self.search_by.value == "Tree Index":
            self._use_tree_index()
            fields = [self.param.tree_index]
        else:
            fields = [self.param.position]

        sidebar_content = pn.Column(
            pn.Card(
                self.search_by,
                *fields,
                self.param.width,
                self.param.height,
                self.param.clear,
                collapsed=False,
                title="Tree plotting options",
                header_background=config.SIDEBAR_BACKGROUND,
                active_header_background=config.SIDEBAR_BACKGROUND,
                styles=config.VCARD_STYLE,
            ),
            self.position_index_warning,
        )
        return sidebar_content

    @param.depends("search_by.value", watch=False)
    def sidebar(self) -> pn.Column:
        """Makes sure the sidebar is updated whenever the search-by value is
        toggled.

        Returns:
            pn.Column: The sidebar content.
        """
        return self.update_sidebar()


class TreesPage(View):
    """Represents the trees page of the tseda application.

    Attributes:
        key (str): A unique identifier for this view within the application.
        title (str): The title displayed on the page.
        data (param.ClassSelector): The main content of the page.

    Methods:
        __init__(self, **params): Initializes the `TreesPage` class with
        provided parameters.
        __panel__() -> pn.Column: Defines the layout of the main content area.
        sidebar() -> pn.Column: Defines the layout of the sidebar content area.
    """

    key = "trees"
    title = "Trees"
    data = param.ClassSelector(class_=Tree)

    def __init__(self, **params):
        super().__init__(**params)
        self.data = Tree(datastore=self.datastore, highlight=self.highlight)
        self.sample_sets = self.datastore.sample_sets_table

    def __panel__(self):
        """Returns the main content of the page.

        Returns:
            pn.Column: The layout for the main content area.
        """
        return pn.Column(
            self.data,
        )

    def sidebar(self):
        """Returns the content of the sidebar.

        Returns:
            pn.Column: The layout for the sidebar.
        """
        return pn.Column(
            pn.pane.HTML(
                "<h2 style='margin: 0;'>Trees</h2>",
                sizing_mode="stretch_width",
            ),
            pn.pane.Markdown(
                (
                    "This section allows you to explore local genealogical "
                    "trees.<br><br>"
                    "Use the controls below to customize the plots and adjust"
                    "parameters."
                ),
                sizing_mode="stretch_width",
            ),
            self.data.sidebar,
            self.data.advanced_options,
            self.sample_sets.sidebar_table,
        )
