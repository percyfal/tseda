"""Which individuals are highlighted, shared between linked plots.

Plots that show the same individuals in different ways (a map of
individuals, bars of their nodes) are linked through one `Highlight`.
Each plot sets it when the user brushes points and reads it to show the
brushing done in another plot.

This is a different thing from the `selected` column of the individuals
table, which says which individuals are included in the analyses.
"""

from collections.abc import Callable, Iterable

import pandas as pd
import param


class Highlight(param.Parameterized):
    """The highlighted individuals, with their nodes.

    The model is keyed by individual id. Plots that draw nodes (the
    sample nodes of an individual) use `nodes` and `set_nodes`, which
    translate with `individual_nodes`.

    The model holds plain data only: it knows nothing about the
    datastore or about widgets.

    Examples:
        >>> highlight = Highlight(individual_nodes={0: [0, 1], 1: [2, 3]})
        >>> highlight.set([1])
        >>> highlight.nodes()
        [2, 3]
        >>> highlight.set_nodes([1])
        >>> highlight.individuals
        [0]
    """

    individuals = param.List(
        default=[],
        doc="Ids of the highlighted individuals, sorted without repeats.",
    )
    individual_nodes = param.Dict(
        default={},
        doc=(
            "Sample node ids of each individual, keyed by individual id. "
            "Individuals that are not in it have no nodes to show."
        ),
    )

    def set(self, ids: Iterable[int]) -> None:
        """Highlight the individuals with the given ids.

        Setting the individuals that are already highlighted does nothing
        and notifies nobody. This stops two linked plots from setting
        each other forever.

        Args:
            ids: Individual ids, in any order; repeats are ignored.
        """
        new = sorted({int(i) for i in ids})
        if new != self.individuals:
            self.individuals = new

    def nodes(self) -> list[int]:
        """Return the nodes of the highlighted individuals.

        Returns:
            Node ids, grouped by individual in increasing id order.
            Individuals without an entry in `individual_nodes` give none.
        """
        individuals: list[int] = self.individuals
        nodes: list[int] = []
        for individual in individuals:
            nodes.extend(self.individual_nodes.get(individual, []))
        return nodes

    def set_nodes(self, nodes: Iterable[int]) -> None:
        """Highlight the individuals that own the given nodes.

        Nodes that belong to no individual are ignored.

        Args:
            nodes: Node ids, in any order.
        """
        owner = {
            node: individual
            for individual, owned in self.individual_nodes.items()
            for node in owned
        }
        self.set({owner[int(n)] for n in nodes if int(n) in owner})


def individual_nodes(individuals: pd.DataFrame) -> dict[int, list[int]]:
    """Return the nodes of each individual, for `Highlight`.

    Args:
        individuals: One row per individual, indexed by individual id,
            with a column `nodes` holding the node ids of the individual.

    Returns:
        Individual id mapped to the list of its node ids.

    Examples:
        >>> table = pd.DataFrame({"nodes": [[0, 1], [2, 3]]}, index=[5, 6])
        >>> individual_nodes(table)
        {5: [0, 1], 6: [2, 3]}
    """
    return {int(key): list(nodes) for key, nodes in individuals.nodes.items()}


def link_highlight(
    highlight: Highlight,
    widget: param.Parameterized,
    to_widget: Callable[[Highlight], list],
    from_widget: Callable[[Highlight, list], None],
) -> Callable[[], None]:
    """Keep the `highlighted` parameter of a widget in step with a model.

    The widget is first given the current highlight. After that, a change
    of the model changes the widget and a brush on the widget changes the
    model, in both cases through the two translation functions. What the
    model gives the widget is not reported back to the model, so the two
    cannot set each other forever. After a brush the widget shows what
    the model says, also when the brush leaves the model unchanged.

    Args:
        highlight: The model to link.
        widget: Object with a list parameter `highlighted`, for example a
            plotting widget.
        to_widget: Return what `widget.highlighted` should be for the
            current model, for example `Highlight.nodes`.
        from_widget: Set the model from the new `widget.highlighted`, for
            example `Highlight.set_nodes`.

    Returns:
        Function that removes the link, to call before the widget is
        replaced so that it stops reacting.

    Examples:
        >>> class Plot(param.Parameterized):
        ...     highlighted = param.List(default=[])
        >>> highlight = Highlight(individual_nodes={0: [0, 1], 1: [2, 3]})
        >>> plot = Plot()
        >>> unlink = link_highlight(
        ...     highlight, plot, Highlight.nodes, Highlight.set_nodes
        ... )
        >>> highlight.set([1])
        >>> plot.highlighted
        [2, 3]
        >>> plot.highlighted = [1]
        >>> highlight.individuals
        [0]
        >>> unlink()
    """
    showing = False

    def show_highlight() -> None:
        """Give the widget what the model says, without reporting it back.

        The widget cannot tell this from a brush by the user. Reporting it
        back would let a widget that cannot show some highlighted
        individuals remove them from the model.
        """
        nonlocal showing
        showing = True
        try:
            widget.highlighted = to_widget(highlight)
        finally:
            showing = False

    def update_widget(event) -> None:
        show_highlight()

    def update_model(event) -> None:
        if showing:
            return
        from_widget(highlight, event.new)
        # The model does not change if the brush leaves the same
        # individuals, but the widget may show less than the model says
        # (one node of two). Show the model again.
        if widget.highlighted != to_widget(highlight):
            show_highlight()

    show_highlight()
    model_watcher = highlight.param.watch(update_widget, "individuals")
    widget_watcher = widget.param.watch(update_model, "highlighted")

    def unlink() -> None:
        highlight.param.unwatch(model_watcher)
        widget.param.unwatch(widget_watcher)

    return unlink
