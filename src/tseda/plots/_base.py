"""What the plots of sample sets have in common."""

from collections.abc import Sequence

import panel as pn
import param
import tskit
from panel.viewable import Viewer

from ._checks import check_unique_names


class HasControls(param.Parameterized):
    """The size and layout of the `controls` of a plot.

    The controls are a vertical stack of widgets that stretch to the width
    they are given, so in a `pn.Row` next to the plot they would take half
    of it. `controls_max_width` caps them; in a narrow place, such as a
    sidebar, they still shrink to fit. Above the plot, in a `pn.Column`,
    `controls_layout="horizontal"` lays the widgets out in a strip that
    wraps onto more lines when the page is narrow.
    """

    controls_max_width = param.Integer(
        default=320,
        bounds=(100, None),
        allow_None=True,
        doc=(
            "Largest width in pixels of vertical `controls`, so that the "
            "plot takes the rest of a row; `None` for no cap. It is "
            "read when `controls` is built, and is not used by "
            "horizontal controls."
        ),
    )
    controls_layout = param.Selector(
        objects=["vertical", "horizontal"],
        default="vertical",
        doc=(
            "`vertical` stacks the widgets of `controls`; `horizontal` "
            "puts them side by side, wrapping onto more lines when there "
            "is no room, to put the controls above the plot. The lists "
            "for choosing sample sets or pairs stay on lines of their "
            "own. It is read when `controls` is built."
        ),
    )
    controls_widget_width = param.Integer(
        default=220,
        bounds=(100, None),
        doc=(
            "Width in pixels of each widget of horizontal `controls`, "
            "except the cards of the tree plot, which size their own "
            "widgets. It is read when `controls` is built."
        ),
    )

    def _fit(self, controls: pn.viewable.Viewable) -> pn.viewable.Viewable:
        """Cap the width of `controls` and let its widgets shrink to fit.

        Widgets have a fixed width of 300 pixels unless they stretch, so
        with a smaller cap they would stick out of the controls.

        Args:
            controls: The panel that holds the widgets of the options.

        Returns:
            `controls`, with `max_width` set and its widgets stretching.
        """
        controls.max_width = self.controls_max_width
        for widget in controls.select(pn.widgets.Widget):
            widget.param.update(sizing_mode="stretch_width", width=None)
        return controls

    def _assemble(
        self, *parts: object, choosers: Sequence[pn.widgets.Widget] = ()
    ) -> pn.viewable.Viewable:
        """Lay out the widgets of the options as `controls_layout` says.

        Args:
            parts: What holds the widgets, in the order of the vertical
                layout: panels, widgets and parameters of the plot.
            choosers: Widgets among `parts` that choose from a long list
                (sample sets, pairs). Horizontally they stretch over lines
                of their own, below the other widgets.

        Returns:
            A column of the widgets, or, horizontally, a column of a
            wrapping row of the widgets and the choosers.
        """
        if self.controls_layout == "vertical":
            if len(parts) == 1 and isinstance(parts[0], pn.Param):
                # Keep the panel of the parameters as it is.
                return self._fit(parts[0])
            stacked = pn.Column(*parts, margin=0, sizing_mode="stretch_width")
            return self._fit(stacked)
        stacked = pn.Column(*parts)
        long = [id(chooser) for chooser in choosers]
        widgets = list(stacked.select(pn.widgets.Widget))
        options = [w for w in widgets if id(w) not in long]
        for widget in options:
            widget.param.update(
                sizing_mode=None, width=self.controls_widget_width
            )
        for chooser in choosers:
            chooser.param.update(sizing_mode="stretch_width", width=None)
        return pn.Column(
            pn.FlexBox(*options, flex_wrap="wrap", gap="0 10px", margin=0),
            *choosers,
            margin=0,
            sizing_mode="stretch_width",
        )


class SampleSetsPlot(HasControls, Viewer):
    """A plot of a tree sequence and some sample sets, redrawn on change.

    Holds the tree sequence and the sample sets with their names, and
    redraws the plot when one of them, or an option of a subclass, changes.
    A subclass names its options in `_watched` and makes the contents of
    the plot in `_build`.
    """

    # The parameters that redraw the plot. One watcher serves them all, so
    # that a batched `param.update` redraws once.
    _watched = ("ts", "sample_sets", "names")

    ts = param.ClassSelector(
        class_=tskit.TreeSequence,
        default=None,
        doc="The tree sequence to analyse.",
    )
    sample_sets = param.Dict(
        default={},
        doc=(
            "Sample set key mapped to the list of its sample node ids; "
            "the plot shows these sets, in this order. A set without "
            "nodes is left out. Assigning the same sets in another order "
            "does not redraw (a dict equals another with the same items); "
            "call `param.trigger('sample_sets')` for that."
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

    def __panel__(self) -> pn.Column:
        """Return the layout that Panel displays for this plot."""
        return self._layout
