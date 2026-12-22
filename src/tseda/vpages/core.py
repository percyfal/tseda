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
