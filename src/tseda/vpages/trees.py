"""Tree page structure.

This is a module to plot local trees. The trees and their options are the
`TreePlot` of `tseda.plots`; the page gives it the tree sequence and the
selection and puts its controls in the sidebar.
"""

import holoviews as hv
import panel as pn
import param

from tseda import config
from tseda.plots import TreePlot

from .core import FollowsSelection, View

hv.extension("bokeh")

HIGHLIGHT_HINT = (
    "Highlight individuals by brushing on the map or the bars of the iGNN "
    "page."
)


class Tree(FollowsSelection, View):
    """The local trees of the tree sequence, coloured by sample set.

    The plot, with its options, is `TreePlot` (`tseda.plots`), which knows
    nothing about the datastore. This page reads the tree sequence, the
    colours of the nodes, the selected samples and the shared highlight
    each time it is shown, so the trees follow what changed meanwhile, and
    passes them to the plot. While the page is shown it also follows the
    selection: when a sample set is recoloured or renamed, or individuals
    move between sets, in the table beside the plot, the trees are drawn
    again. A page that is not shown waits until it is shown again, and a
    change of the highlight does not draw a page that is hidden.

    Attributes:
        plot (TreePlot): The trees, their options and the controls.
        clear (pn.widgets.Button): Button that removes the highlight.
    """

    def __init__(self, **params):
        super().__init__(**params)
        self.plot = TreePlot()
        for card in self.plot.controls:
            if isinstance(card, pn.Card):
                card.param.update(
                    header_background=config.SIDEBAR_BACKGROUND,
                    active_header_background=config.SIDEBAR_BACKGROUND,
                    styles=config.VCARD_STYLE,
                )
        self.clear = pn.widgets.Button(name="Clear highlight")
        self.clear.on_click(lambda event: self.clear_highlighted())
        self._follow_selection()

    def _highlighted_nodes(self) -> list[int]:
        """Return the nodes of the shared highlight."""
        if self.highlight is None:
            return []
        return [int(node) for node in self.highlight.nodes()]

    def clear_highlighted(self) -> None:
        """Remove the highlight, here and on the pages that share it."""
        if self.highlight is not None:
            self.highlight.set([])
        self.plot.highlighted = []

    def _update_plot(self) -> None:
        """Give the plot the tree sequence and the current selection."""
        selection = self.datastore.selection
        self.plot.param.update(
            ts=self.datastore.tsm.ts,
            colors=selection.node_colors(),
            tracked=selection.selected_nodes(),
            highlighted=self._highlighted_nodes(),
        )

    def __panel__(self) -> pn.Column:
        """Return the main content of the Trees page.

        Returns:
            The trees, or a notice if the position or tree index does not
            exist, with the slider and the navigation buttons. The trees
            are drawn, or drawn again, each time the page is shown.
        """
        self._update_plot()
        return self.plot.__panel__()

    def sidebar(self) -> pn.Column:
        """Return the controls of the plot and the highlight button.

        Returns:
            The sidebar content.
        """
        return pn.Column(
            self.plot.controls,
            self.clear,
            pn.pane.Markdown(HIGHLIGHT_HINT),
        )


class TreesPage(View):
    """Represents the trees page of the tseda application.

    Attributes:
        key (str): A unique identifier for this view within the application.
        title (str): The title displayed on the page.
        data (Tree): The main content of the page.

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
            self.data.sidebar(),
            self.sample_sets.sidebar_table,
        )
