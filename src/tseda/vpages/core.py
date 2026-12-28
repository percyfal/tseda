"""Core vpages module.

Provides View helper class for panel plots and helper functions common to
pages.
"""

from typing import ClassVar

import panel as pn
import param
from panel.viewable import Viewer

from tseda.config_card import ConfigCard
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


class FollowsSelectionWithAlert(FollowsSelection):
    """Follow the selection also when the view shows an alert, not the plot.

    A view that needs some sample sets shows an alert while too few are
    selected. If it returned the alert or the plot from `__panel__`, a
    browser that shows the alert would keep showing it when sample sets are
    selected, because Panel asks for the content once, and the plot layout
    that `FollowsSelection` looks at would never have been rendered.

    This view instead returns one column that stays the same, and puts the
    alert or the plot in it. The column is what a browser shows, so it also
    tells if the view is shown, and the content is swapped when the
    selection changes while the view is shown.

    The view writes `_update_plot` and `_content` (the alert, or
    `self.plot.__panel__()`); it needs no `__panel__`.
    """

    @property
    def _column(self) -> pn.Column:
        """The column that holds the content; one for each view."""
        if "_content_column" not in self.__dict__:
            self.__dict__["_content_column"] = pn.Column(
                margin=0, sizing_mode="stretch_width"
            )
        return self.__dict__["_content_column"]

    def _content(self):
        """Return what to show now: the alert, or the plot."""
        raise NotImplementedError

    def _show(self) -> None:
        """Give the plot the selection and put the content in the column."""
        self._update_plot()
        self._column[:] = [self._content()]

    def _is_shown(self) -> bool:
        """Tell if the column is in a page that a browser shows."""
        return bool(self._column._models)

    def _follow(self, *events) -> None:
        """Show the new selection, if the view is shown."""
        if self._is_shown():
            self._show()

    def __panel__(self) -> pn.Column:
        """Return the column, with the content for the current selection."""
        self._show()
        return self._column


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

    config_card = param.ClassSelector(
        class_=ConfigCard,
        default=None,
        doc=(
            "The card that saves and loads configurations of the selection, "
            "shared by the pages. `None` when the app has none."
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
