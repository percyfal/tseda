"""Core vpages module.

Provides View helper class for panel plots and helper functions common to
pages.
"""

from typing import ClassVar

import panel as pn
import param
from panel.viewable import Viewer

from tseda.datastore import DataStore
from tseda.selection import Highlight


class FollowsSelection:
    """Redraw the plot of a page when the selection changes while it is shown.

    A page is drawn when it is shown, but a change made in a table beside
    the plots (a sample set renamed or recoloured, individuals moved to
    another set) happens while it is shown. A page with this mixin watches
    the `version` of the individuals table and, if its plot is in a page
    that a browser shows, draws it again from the new selection. A page
    that is not shown waits until it is shown again, so plots are not
    recomputed for nothing.

    The page must have a `plot` (a `tseda.plots` plot with a `__panel__`
    that returns the same layout every time), a `datastore`, and a method
    `_update_plot` that gives the plot the current selection. It calls
    `_follow_selection` once when it is made.
    """

    def _follow_selection(self) -> None:
        """Start to watch the selection."""
        self.datastore.individuals_table.param.watch(self._follow, "version")

    def _is_shown(self) -> bool:
        """Tell if the plot is in a page that a browser shows.

        Panel forgets the models of a layout that is no longer shown, so
        none is left once the user has gone to another page.
        """
        return bool(self.plot.__panel__()._models)

    def _follow(self, *events) -> None:
        """Draw the plot from the new selection, if it is shown."""
        if self._is_shown():
            self._update_plot()

    def _update_plot(self) -> None:
        """Give the plot the current selection."""
        raise NotImplementedError


class View(Viewer):
    """Base class of the pages and plots.

    Widgets defined in the class body belong to the class, so every object
    of it, in every browser session, would share them (their value, their
    visibility, their text). A subclass lists the names of such widgets in
    `own_widgets`, and each object gets its own copy of them.
    """

    own_widgets: ClassVar[tuple[str, ...]] = ()

    key = param.String()
    title = param.String()
    highlight = param.ClassSelector(
        class_=Highlight,
        default=None,
        doc=(
            "Highlighted individuals, shared by the pages that link their "
            "plots. The app gives every page the same one."
        ),
    )

    show_map = param.Boolean(
        default=True,
        doc=(
            "Show the map. The pages that have one leave it out when this "
            "is False; the other pages ignore it."
        ),
    )

    def __init__(self, *, datastore: DataStore, **params):
        super().__init__(**params)
        self.datastore = datastore
        self._own_widgets()

    def _own_widgets(self) -> None:
        """Give this object its own copy of the widgets in `own_widgets`."""
        for name in self.own_widgets:
            setattr(self, name, getattr(self, name).clone())

    def sidebar(self):
        return pn.Column(pn.pane.Markdown(f"# {self.title}"))
