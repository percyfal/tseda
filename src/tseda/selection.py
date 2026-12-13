"""Which individuals are highlighted, shared between linked plots.

Plots that show the same individuals in different ways (a map of
individuals, bars of their nodes) are linked through one `Highlight`.
Each plot sets it when the user brushes points and reads it to show the
brushing done in another plot.

This is a different thing from the `selected` column of the individuals
table, which says which individuals are included in the analyses.
"""

import dataclasses
from collections.abc import Callable, Iterable, Mapping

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


def sample_sets_of(
    individuals: pd.DataFrame, only_selected: bool = True
) -> dict[int, list[int]]:
    """Group the sample nodes of the individuals by sample set.

    Args:
        individuals: One row per individual, with the columns
            `sample_set_id`, `selected` and `nodes` (the node ids of the
            individual).
        only_selected: Leave out the individuals that are not selected.

    Returns:
        Sample set id mapped to the node ids of its individuals. The keys
        come in the order in which the sample sets first appear among the
        individuals, not sorted: this order sets the order of legends and
        colours. A set whose individuals have no nodes maps to an empty
        list.

    Examples:
        >>> table = pd.DataFrame(
        ...     {
        ...         "sample_set_id": [1, 0, 1],
        ...         "selected": [True, True, False],
        ...         "nodes": [[0, 1], [2, 3], [4, 5]],
        ...     }
        ... )
        >>> sample_sets_of(table)
        {1: [0, 1], 0: [2, 3]}
        >>> sample_sets_of(table, only_selected=False)
        {1: [0, 1, 4, 5], 0: [2, 3]}
    """
    sample_sets: dict[int, list[int]] = {}
    rows = zip(
        individuals.sample_set_id,
        individuals.selected,
        individuals.nodes,
        strict=True,
    )
    for sample_set_id, selected, nodes in rows:
        if only_selected and not selected:
            continue
        sample_sets.setdefault(sample_set_id, []).extend(nodes)
    return sample_sets


def sample_to_individual(individuals: pd.DataFrame) -> dict[int, int]:
    """Map each sample node to the id of the individual that owns it.

    Args:
        individuals: One row per individual, indexed by individual id,
            with a column `nodes`.

    Returns:
        Node id mapped to individual id, for every individual whether it
        is selected or not.

    Examples:
        >>> table = pd.DataFrame({"nodes": [[0, 1], [2]]}, index=[4, 7])
        >>> sample_to_individual(table)
        {0: 4, 1: 4, 2: 7}
    """
    owner: dict[int, int] = {}
    for individual, nodes in individuals.nodes.items():
        for node in nodes:
            owner[node] = individual
    return owner


def all_nodes(individuals: pd.DataFrame) -> list[int]:
    """Return the sample nodes of all individuals.

    Args:
        individuals: One row per individual, with a column `nodes`.

    Returns:
        Node ids, grouped by individual in table order.

    Examples:
        >>> all_nodes(pd.DataFrame({"nodes": [[0, 1], [], [2]]}))
        [0, 1, 2]
    """
    return [node for nodes in individuals.nodes for node in nodes]


def selected_individual_nodes(individuals: pd.DataFrame) -> list[int]:
    """Return the sample nodes of the selected individuals.

    Args:
        individuals: One row per individual, with the columns `selected`
            and `nodes`.

    Returns:
        Node ids, grouped by individual in table order.

    Examples:
        >>> table = pd.DataFrame(
        ...     {"selected": [True, False, True], "nodes": [[0], [1], [2]]}
        ... )
        >>> selected_individual_nodes(table)
        [0, 2]
    """
    chosen = individuals.loc[individuals.selected]
    return [int(node) for nodes in chosen.nodes for node in nodes]


def sample_set_names(sample_sets: pd.DataFrame) -> dict[int, str]:
    """Return the name of each sample set.

    Args:
        sample_sets: One row per sample set, indexed by sample set id,
            with a column `name`.

    Returns:
        Sample set id mapped to its name.

    Examples:
        >>> table = pd.DataFrame({"name": ["A", "B"]}, index=[0, 3])
        >>> sample_set_names(table)
        {0: 'A', 3: 'B'}
    """
    return dict(zip(sample_sets.index, sample_sets["name"], strict=True))


def colors_by_name(sample_sets: pd.DataFrame) -> dict[str, str]:
    """Return the colour of each sample set, keyed by its name.

    Names are not guaranteed to be unique: of two sets with the same
    name only the last is kept. Look colours up by id where that matters
    (see `colors_of`).

    Args:
        sample_sets: One row per sample set, with the columns `name` and
            `color`.

    Returns:
        Sample set name mapped to colour.

    Examples:
        >>> table = pd.DataFrame(
        ...     {"name": ["A", "B"], "color": ["red", "blue"]}
        ... )
        >>> colors_by_name(table)
        {'A': 'red', 'B': 'blue'}
    """
    return dict(zip(sample_sets["name"], sample_sets["color"], strict=True))


def colors_of(
    sample_set_ids: Iterable[int], sample_sets: pd.DataFrame
) -> dict[str, str]:
    """Return the colour of the given sample sets, keyed by name.

    Colours are looked up by id, so sets with the same name keep their own
    colour (the later one wins the key).

    Args:
        sample_set_ids: Ids of the sample sets, in the order wanted.
        sample_sets: One row per sample set, indexed by sample set id,
            with the columns `name` and `color`.

    Returns:
        Sample set name mapped to colour, in the order of the ids.

    Raises:
        KeyError: If an id has no row in `sample_sets`.

    Examples:
        >>> table = pd.DataFrame(
        ...     {"name": ["A", "B"], "color": ["red", "blue"]}, index=[0, 1]
        ... )
        >>> colors_of([1, 0], table)
        {'B': 'blue', 'A': 'red'}
    """
    names = sample_set_names(sample_sets)
    return {names[key]: sample_sets.color[key] for key in sample_set_ids}


def drop_empty(
    sample_sets: dict[int, list[int]],
) -> dict[int, list[int]]:
    """Leave out the sample sets that have no nodes.

    Args:
        sample_sets: Sample set id mapped to node ids, as returned by
            `sample_sets_of`.

    Returns:
        The sets with at least one node, in the same order.

    Examples:
        >>> drop_empty({1: [0, 1], 2: []})
        {1: [0, 1]}
    """
    return {key: nodes for key, nodes in sample_sets.items() if nodes}


def individual_colors(
    individuals: pd.DataFrame, sample_sets: pd.DataFrame
) -> pd.Series:
    """Return the colour of the selected individuals.

    Args:
        individuals: One row per individual, indexed by individual id,
            with the columns `sample_set_id` and `selected`.
        sample_sets: One row per sample set, indexed by sample set id,
            with a column `color`.

    Returns:
        Colour of each selected individual, indexed by individual id.
        Individuals whose sample set has no row in `sample_sets` have no
        colour and are left out.

    Examples:
        >>> people = pd.DataFrame(
        ...     {"sample_set_id": [0, 1, 9], "selected": [True, False, True]}
        ... )
        >>> sets = pd.DataFrame({"color": ["red", "blue"]}, index=[0, 1])
        >>> individual_colors(people, sets).to_dict()
        {0: 'red'}
    """
    merged = pd.merge(
        individuals,
        sample_sets,
        left_on="sample_set_id",
        right_index=True,
    )
    return merged.loc[merged.selected].color


def node_colors(
    individuals: pd.DataFrame, sample_sets: pd.DataFrame
) -> dict[int, str]:
    """Return the colour of every sample node, by its sample set.

    Args:
        individuals: One row per individual, with the columns
            `sample_set_id` and `nodes`.
        sample_sets: One row per sample set, indexed by sample set id,
            with a column `color`.

    Returns:
        Node id mapped to the colour of the sample set of its individual,
        whether the individual is selected or not. Nodes of an individual
        whose sample set has no row (for example an individual without a
        population, -1) have no entry.

    Examples:
        >>> people = pd.DataFrame(
        ...     {"sample_set_id": [0, -1], "nodes": [[0, 1], [2]]}
        ... )
        >>> sets = pd.DataFrame({"color": ["red"]}, index=[0])
        >>> node_colors(people, sets)
        {0: 'red', 1: 'red'}
    """
    palette = sample_sets.color
    colors: dict[int, str] = {}
    for sample_set_id, nodes in zip(
        individuals.sample_set_id, individuals.nodes, strict=True
    ):
        if sample_set_id not in palette.index:
            continue
        for node in nodes:
            colors[int(node)] = palette[sample_set_id]
    return colors


@dataclasses.dataclass(frozen=True)
class SelectionDescription:
    """What the user has chosen, as plain data.

    The description is applied to the individuals table by `resolve`, which
    leaves the table itself alone. It has four parts, applied in this
    order: the population reassignments and then the individual
    assignments decide the sample set of each individual, the excluded
    sample sets decide which individuals are not selected, and the
    overrides then force individuals in or out.

    Attributes:
        excluded_sets: Ids of the sample sets whose individuals are not
            selected. The default, none, selects every sample set,
            including sets that are created later and individuals
            without a population (-1).
        reassignments: Population id mapped to the sample set id that its
            individuals are given instead of the population id. An empty
            mapping keeps every individual in the sample set of its
            population.
        assignments: Individual id mapped to a sample set id. This moves
            single individuals, after the reassignments, so it also moves
            an individual out of a reassigned population. Ids that are
            not in the table are ignored.
        overrides: Individual id mapped to `True` (selected) or `False`
            (not selected), whatever the excluded sample sets say. Ids
            that are not in the table are ignored. One mapping cannot
            hold an individual as both selected and not selected.

    The arguments are copied, so later changes to the objects passed in do
    not change the description. Use `dataclasses.replace` to derive a new
    description.

    Examples:
        >>> description = SelectionDescription(excluded_sets=[0, 2])
        >>> sorted(description.excluded_sets)
        [0, 2]
        >>> SelectionDescription().excluded_sets
        frozenset()
    """

    excluded_sets: frozenset[int] = frozenset()
    reassignments: Mapping[int, int] = dataclasses.field(default_factory=dict)
    assignments: Mapping[int, int] = dataclasses.field(default_factory=dict)
    overrides: Mapping[int, bool] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        """Copy the arguments into plain, unshared containers."""
        excluded = frozenset(int(i) for i in self.excluded_sets)
        object.__setattr__(self, "excluded_sets", excluded)
        reassignments = {
            int(population): int(sample_set)
            for population, sample_set in self.reassignments.items()
        }
        object.__setattr__(self, "reassignments", reassignments)
        assignments = {
            int(individual): int(sample_set)
            for individual, sample_set in self.assignments.items()
        }
        object.__setattr__(self, "assignments", assignments)
        overrides = {
            int(individual): bool(value)
            for individual, value in self.overrides.items()
        }
        object.__setattr__(self, "overrides", overrides)


def resolve(
    description: SelectionDescription, individuals: pd.DataFrame
) -> pd.DataFrame:
    """Apply a selection description to the individuals table.

    The `sample_set_id` and `selected` columns of the input are ignored:
    the sample set starts as `population`. Nothing is written to `individuals`.

    Args:
        description: The choices to apply.
        individuals: One row per individual, indexed by individual id,
            with a column `population`.

    Returns:
        A copy of `individuals` in which `sample_set_id` and `selected`
        are replaced (or added if missing); the other columns, the index
        and the order of the rows are as in the input. It can be given to
        `sample_sets_of`, `node_colors` and the other functions on the
        individuals table.

    Examples:
        >>> table = pd.DataFrame(
        ...     {"population": [0, 1, 1, 1]}, index=[10, 11, 12, 13]
        ... )
        >>> description = SelectionDescription(
        ...     excluded_sets=[2],
        ...     reassignments={1: 0},
        ...     assignments={13: 2},
        ...     overrides={12: False},
        ... )
        >>> resolve(description, table)[["sample_set_id", "selected"]]
            sample_set_id  selected
        10              0      True
        11              0      True
        12              0     False
        13              2     False
    """
    sample_set_id = individuals["population"].replace(
        dict(description.reassignments)
    )
    moved = pd.Series(dict(description.assignments), dtype=sample_set_id.dtype)
    moved = moved[moved.index.isin(sample_set_id.index)]
    sample_set_id.loc[moved.index] = moved
    selected = ~sample_set_id.isin(description.excluded_sets)
    forced = pd.Series(dict(description.overrides), dtype=bool)
    forced = forced[forced.index.isin(selected.index)]
    selected.loc[forced.index] = forced
    resolved = individuals.copy()
    resolved["sample_set_id"] = sample_set_id
    resolved["selected"] = selected
    return resolved


def sample_set_problems(
    individuals: pd.DataFrame, sample_sets: pd.DataFrame
) -> list[str]:
    """List what stops the sample sets in use from being named and coloured.

    Only the sample sets that are in use are checked: those with at least
    one selected individual that has nodes. Problems in other sets do not
    matter for what is plotted.

    Args:
        individuals: One row per individual, with the columns
            `sample_set_id`, `selected` and `nodes`, for example the result
            of `resolve`.
        sample_sets: One row per sample set, indexed by sample set id, with
            a column `name`.

    Returns:
        One message per problem, empty if there is none: a sample set that
        is not in `sample_sets` (for example individuals without a
        population, -1) and sample sets that share a name.

    Examples:
        >>> people = pd.DataFrame(
        ...     {
        ...         "sample_set_id": [0, 1, -1],
        ...         "selected": [True, True, True],
        ...         "nodes": [[0], [1], [2]],
        ...     }
        ... )
        >>> sets = pd.DataFrame({"name": ["A", "A"]}, index=[0, 1])
        >>> for message in sample_set_problems(people, sets):
        ...     print(message)
        Sample set -1 has selected samples but is not in the sample sets table.
        Sample sets 0, 1 share the name 'A'.
    """
    in_use = [
        key
        for key, nodes in sample_sets_of(individuals).items()
        if len(nodes) > 0
    ]
    problems = [
        f"Sample set {key} has selected samples but is not in the "
        "sample sets table."
        for key in in_use
        if key not in sample_sets.index
    ]
    names = sample_set_names(sample_sets)
    ids_by_name: dict[str, list[int]] = {}
    for key in in_use:
        if key in names:
            ids_by_name.setdefault(names[key], []).append(key)
    for name, keys in ids_by_name.items():
        if len(keys) > 1:
            ids = ", ".join(str(key) for key in sorted(keys))
            problems.append(f"Sample sets {ids} share the name {name!r}.")
    return problems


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
