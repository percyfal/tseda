"""Which individuals are highlighted, shared between linked plots.

Plots that show the same individuals in different ways (a map of
individuals, bars of their nodes) are linked through one `Highlight`.
Each plot sets it when the user brushes points and reads it to show the
brushing done in another plot.

This is a different thing from the `selected` column of the individuals
table, which says which individuals are included in the analyses.
"""

import dataclasses
from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np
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


def names_of(
    sample_set_ids: Iterable[int], sample_sets: pd.DataFrame
) -> dict[int, str]:
    """Return the name of the given sample sets, also those without a row.

    Args:
        sample_set_ids: Ids of the sample sets, in the order wanted.
        sample_sets: One row per sample set, indexed by sample set id,
            with a column `name`.

    Returns:
        Sample set id mapped to its name, in the order of the ids. A set
        without a row (for example -1, individuals without a population)
        is called "Set <id>", so that it can be labelled in a plot. If a
        set of the table already has that name, " (no row)" is added, so
        that the labels of the sets stay different.

    Examples:
        >>> table = pd.DataFrame({"name": ["A", "B"]}, index=[0, 3])
        >>> names_of([3, -1], table)
        {3: 'B', -1: 'Set -1'}
        >>> table = pd.DataFrame({"name": ["Set -1"]}, index=[0])
        >>> names_of([0, -1], table)
        {0: 'Set -1', -1: 'Set -1 (no row)'}
    """
    names = sample_set_names(sample_sets)
    taken = set(names.values())
    labels: dict[int, str] = {}
    for key in sample_set_ids:
        if key in names:
            labels[key] = names[key]
            continue
        label = f"Set {key}"
        while label in taken:
            label += " (no row)"
        taken.add(label)
        labels[key] = label
    return labels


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
        Sample set name mapped to colour, in the order of the ids. A set
        without a row is called "Set <id>" (see `names_of`) and gets
        `NO_COLOR`.

    Examples:
        >>> table = pd.DataFrame(
        ...     {"name": ["A", "B"], "color": ["red", "blue"]}, index=[0, 1]
        ... )
        >>> colors_of([1, 0], table)
        {'B': 'blue', 'A': 'red'}
    """
    ids = list(sample_set_ids)
    names = names_of(ids, sample_sets)
    palette = sample_sets.color
    return {
        names[key]: palette[key] if key in palette.index else NO_COLOR
        for key in ids
    }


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


NO_COLOR = "#999999"
"""Colour of an individual whose sample set has no row, a neutral grey."""


def individual_details(
    individuals: pd.DataFrame, sample_sets: pd.DataFrame
) -> pd.DataFrame:
    """Collect what a plot shows when hovering over an individual.

    Args:
        individuals: One row per individual, indexed by individual id, with
            the columns `name`, `population` and `sample_set_id`.
        sample_sets: One row per sample set, indexed by sample set id,
            with a column `name`.

    Returns:
        One row per individual, with the same index and the columns `name`,
        `sample set` and `population`. An individual without a name (the
        metadata has none, or it is empty) is called "individual <id>",
        so that a tooltip never shows a missing value. `sample set` is the
        name of the sample set of the individual, "Set <id>" if the set has
        no row (see `names_of`).

    Examples:
        >>> people = pd.DataFrame(
        ...     {
        ...         "name": ["tsk_1", None],
        ...         "population": [0, 1],
        ...         "sample_set_id": [0, -1],
        ...     },
        ...     index=[4, 7],
        ... )
        >>> sets = pd.DataFrame({"name": ["CEU"]}, index=[0])
        >>> details = individual_details(people, sets)
        >>> details["name"].tolist(), details["sample set"].tolist()
        (['tsk_1', 'individual 7'], ['CEU', 'Set -1'])
    """
    names = individuals["name"].astype("object")
    missing = names.isna() | (names.astype(str).str.strip() == "")
    names = names.where(
        ~missing, [f"individual {i}" for i in individuals.index]
    )
    set_ids = individuals["sample_set_id"]
    set_names = names_of(sorted(set(set_ids)), sample_sets)
    return pd.DataFrame(
        {
            "name": names,
            "sample set": set_ids.map(set_names),
            "population": individuals["population"],
        },
        index=individuals.index,
    )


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
        Colour of each selected individual, indexed by individual id, in
        the order of `individuals`. An individual whose sample set has no
        row in `sample_sets` (for example one without a population, -1)
        gets `NO_COLOR`, so that every selected individual can be drawn.

    Examples:
        >>> people = pd.DataFrame(
        ...     {"sample_set_id": [0, 1, 9], "selected": [True, False, True]}
        ... )
        >>> sets = pd.DataFrame({"color": ["red", "blue"]}, index=[0, 1])
        >>> individual_colors(people, sets).to_dict()
        {0: 'red', 2: '#999999'}
    """
    chosen = individuals.loc[individuals.selected]
    colors = chosen.sample_set_id.map(sample_sets.color)
    return colors.fillna(NO_COLOR).rename("color")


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


class _FrozenDict(dict):
    """A dictionary that cannot be changed after it is made.

    It is a `dict` (so it compares equal to one, `json` can write it and
    `dataclasses.asdict` can copy it) whose methods that change it raise
    `TypeError`. `copy` gives an ordinary dictionary.
    """

    def _read_only(self, *args, **kwargs):
        raise TypeError("This mapping is read-only.")

    __setitem__ = _read_only
    __delitem__ = _read_only
    __ior__ = _read_only
    clear = _read_only
    pop = _read_only
    popitem = _read_only
    setdefault = _read_only
    update = _read_only

    def __reduce__(self):
        """Rebuild from the items, for `copy` and `pickle`."""
        return (_FrozenDict, (dict(self),))


@dataclasses.dataclass(frozen=True)
class SelectionDescription:
    """What the user has chosen, as plain data.

    The description is applied to the individuals table by `resolve`, which
    leaves the table itself alone. It has four parts for the individuals,
    applied in this order: the population reassignments and then the individual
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
        added_sets: Sample sets created by the user: sample set id mapped
            to `(name, color)`. Use `next_sample_set_id` for the id.
        renamed: Sample set id mapped to a new name, for sample sets of
            the data and added ones. Ids that do not exist are ignored.
        recolored: Sample set id mapped to a new colour, like `renamed`.

    The last three describe the sample sets table, which `resolve_sample_sets`
    derives from the table of the data (one sample set per population).

    The arguments are copied, so later changes to the objects passed in do
    not change the description, and the mappings are read-only: a
    description never changes after it is made. Use `dataclasses.replace`
    to derive a new one. `dataclasses.asdict` keeps the read-only mappings;
    call `.copy()` on one (or `dict(...)`) for an ordinary dictionary that
    can be edited.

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
    added_sets: Mapping[int, tuple[str, str]] = dataclasses.field(
        default_factory=dict
    )
    renamed: Mapping[int, str] = dataclasses.field(default_factory=dict)
    recolored: Mapping[int, str] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        """Copy the arguments into plain, unshared containers."""
        excluded = frozenset(int(i) for i in self.excluded_sets)
        object.__setattr__(self, "excluded_sets", excluded)
        reassignments = {
            int(population): int(sample_set)
            for population, sample_set in self.reassignments.items()
        }
        object.__setattr__(self, "reassignments", _FrozenDict(reassignments))
        assignments = {
            int(individual): int(sample_set)
            for individual, sample_set in self.assignments.items()
        }
        object.__setattr__(self, "assignments", _FrozenDict(assignments))
        overrides = {
            int(individual): bool(value)
            for individual, value in self.overrides.items()
        }
        object.__setattr__(self, "overrides", _FrozenDict(overrides))
        added = {
            int(sample_set): (str(name), str(color))
            for sample_set, (name, color) in self.added_sets.items()
        }
        object.__setattr__(self, "added_sets", _FrozenDict(added))
        renamed = {int(key): str(name) for key, name in self.renamed.items()}
        object.__setattr__(self, "renamed", _FrozenDict(renamed))
        recolored = {
            int(key): str(color) for key, color in self.recolored.items()
        }
        object.__setattr__(self, "recolored", _FrozenDict(recolored))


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


def resolve_sample_sets(
    description: SelectionDescription, base: pd.DataFrame
) -> pd.DataFrame:
    """Apply the sample set edits of a description to the sample sets table.

    Args:
        description: The choices to apply; only `added_sets`, `renamed`
            and `recolored` are used.
        base: The sample sets of the data, one row per sample set, indexed
            by sample set id, with the columns `name`, `color` and
            `predefined`. It is never changed.

    Returns:
        A new table with the same columns and index name: the rows of
        `base` in their order, then the added sets in order of their id,
        with names and colours replaced where edited. `predefined` is
        `True` for the rows of `base` and `False` for added ones. Edits of
        ids that do not exist are ignored, and so are added sets whose id
        is in `base` (the data wins).

    Examples:
        >>> base = pd.DataFrame(
        ...     {"name": ["CEU"], "color": ["red"], "predefined": [True]},
        ...     index=pd.Index([0], name="sample_set_id"),
        ... )
        >>> description = SelectionDescription(
        ...     added_sets={1: ("mine", "blue")}, renamed={0: "Utah"}
        ... )
        >>> resolved = resolve_sample_sets(description, base)
        >>> resolved.name.tolist(), resolved.predefined.tolist()
        (['Utah', 'mine'], [True, False])
    """
    resolved: pd.DataFrame = base[["name", "color", "predefined"]].copy()
    resolved["predefined"] = True
    added = {
        key: value
        for key, value in sorted(description.added_sets.items())
        if key not in base.index
    }
    if added:
        rows = pd.DataFrame(
            {
                "name": [name for name, _ in added.values()],
                "color": [color for _, color in added.values()],
                "predefined": False,
            },
            index=pd.Index(list(added), name=base.index.name),
        )
        resolved = pd.concat([resolved, rows])
    for column, edits in (
        ("name", description.renamed),
        ("color", description.recolored),
    ):
        known = {k: v for k, v in edits.items() if k in resolved.index}
        if known:
            resolved.loc[list(known), column] = list(known.values())
    return resolved


def next_sample_set_id(
    base: pd.DataFrame, description: SelectionDescription
) -> int:
    """Return the id for a new sample set: one more than the largest.

    Args:
        base: The sample sets of the data, indexed by sample set id.
        description: The description with the sets added so far.

    Returns:
        The largest id in `base` or in `description.added_sets` plus one,
        or 0 if there are none.

    Examples:
        >>> base = pd.DataFrame({"name": ["A", "B"]}, index=[0, 1])
        >>> next_sample_set_id(base, SelectionDescription())
        2
        >>> next_sample_set_id(
        ...     base, SelectionDescription(added_sets={5: ("C", "red")})
        ... )
        6
    """
    ids = {int(key) for key in base.index} | set(description.added_sets)
    return max(ids) + 1 if ids else 0


def unused_color(used: Iterable[str], palette: Sequence[str]) -> str:
    """Return the first colour of the palette that is not yet used.

    Args:
        used: Colours that sample sets have.
        palette: Colours to choose from, in order of preference.

    Returns:
        The first colour of `palette` not in `used`. When all are used,
        the palette is cycled: the colour at the position given by the
        number of used colours.

    Raises:
        ValueError: If the palette is empty.

    Examples:
        >>> unused_color(["red"], ["red", "green", "blue"])
        'green'
        >>> palette = ["red", "green", "blue"]
        >>> unused_color(["red", "green", "blue", "red"], palette)
        'green'
    """
    if len(palette) == 0:
        raise ValueError("The palette has no colours.")
    taken = list(used)
    for color in palette:
        if color not in taken:
            return color
    return palette[len(taken) % len(palette)]


def check_sample_set_name(
    name: str, sample_sets: pd.DataFrame, ignoring: int | None = None
) -> str:
    """Check a name for a new or renamed sample set.

    Args:
        name: The name wanted.
        sample_sets: The sample sets table (as from `resolve_sample_sets`),
            indexed by sample set id, with a column `name`.
        ignoring: Id of a sample set that is being renamed, which may keep
            its own name.

    Returns:
        The name without leading and trailing spaces.

    Raises:
        ValueError: If the name is blank or another sample set has it.

    Examples:
        >>> sets = pd.DataFrame({"name": ["A", "B"]}, index=[0, 1])
        >>> check_sample_set_name(" C ", sets)
        'C'
        >>> check_sample_set_name("A", sets, ignoring=0)
        'A'
    """
    clean = name.strip()
    if not clean:
        raise ValueError("The sample set name is empty.")
    names = sample_sets["name"]
    others = (
        names
        if ignoring is None
        else names.drop(labels=ignoring, errors="ignore")
    )
    if clean in others.to_numpy():
        raise ValueError(f"The sample set name {clean!r} is already in use.")
    return clean


def check_unique_sample_set_names(sample_sets: pd.DataFrame) -> None:
    """Check that no two sample sets have the same name.

    Plots and controls label sample sets by name, so each name must belong
    to one set. Names that are typed in are checked one by one
    (`check_sample_set_name`); this checks the names that come with the data,
    for example from the populations of a tree sequence.

    Args:
        sample_sets: The sample sets table, indexed by sample set id, with
            a column `name`.

    Raises:
        ValueError: If two sample sets have the same name; the message names
            the sets.

    Examples:
        >>> check_unique_sample_set_names(
        ...     pd.DataFrame({"name": ["A", "B"]}, index=[0, 1])
        ... )
        >>> check_unique_sample_set_names(
        ...     pd.DataFrame({"name": ["A", "A"]}, index=[0, 1])
        ... )
        Traceback (most recent call last):
        ...
        ValueError: Sample sets must have different names, but 'A' is the name of the sample sets 0, 1; give each sample set its own name.
    """  # noqa: E501
    names = sample_sets["name"]
    taken = names[names.duplicated(keep=False)]
    if taken.empty:
        return
    problems = [
        f"{name!r} is the name of the sample sets "
        + ", ".join(str(key) for key in ids.index)
        for name, ids in taken.groupby(taken)
    ]
    raise ValueError(
        "Sample sets must have different names, but "
        + "; ".join(problems)
        + "; give each sample set its own name."
    )


def remove_sample_set(
    description: SelectionDescription,
    sample_set_id: int,
    base: pd.DataFrame,
) -> SelectionDescription:
    """Remove a sample set that the user added.

    Every mention of the set is removed from the description, so its
    individuals go back to the sample set of their population (or of the
    reassignment of their population), and a set that later gets the same
    id does not inherit an old choice.

    Args:
        description: The description to start from, which is not changed.
        sample_set_id: Id of an added sample set.
        base: The sample sets of the data, indexed by sample set id. A
            description saved earlier may have an added set with the id
            of a set of the data (see `edit_problems`); that id is the
            data's, so removing it is refused.

    Returns:
        A new description without the sample set.

    Raises:
        ValueError: If the id is not that of an added sample set, or is
            the id of a sample set of the data. Sample sets of the data
            cannot be removed.

    Examples:
        >>> description = SelectionDescription(
        ...     added_sets={3: ("mine", "red")},
        ...     assignments={10: 3, 11: 0},
        ...     excluded_sets=[3],
        ... )
        >>> base = pd.DataFrame({"name": ["A"]}, index=[0])
        >>> removed = remove_sample_set(description, 3, base)
        >>> dict(removed.assignments), sorted(removed.excluded_sets)
        ({11: 0}, [])
    """
    in_data = sample_set_id in {int(key) for key in base.index}
    if in_data or sample_set_id not in description.added_sets:
        raise ValueError(
            f"Sample set {sample_set_id} was not added by the user and "
            "cannot be removed."
        )

    def keep(edits: Mapping[int, str]) -> dict[int, str]:
        return {k: v for k, v in edits.items() if k != sample_set_id}

    return dataclasses.replace(
        description,
        excluded_sets=description.excluded_sets - {sample_set_id},
        reassignments={
            k: v
            for k, v in description.reassignments.items()
            if v != sample_set_id
        },
        assignments={
            k: v
            for k, v in description.assignments.items()
            if v != sample_set_id
        },
        added_sets={
            k: v
            for k, v in description.added_sets.items()
            if k != sample_set_id
        },
        renamed=keep(description.renamed),
        recolored=keep(description.recolored),
    )


def edit_problems(
    description: SelectionDescription, base: pd.DataFrame
) -> list[str]:
    """List the edits of a description that do not fit the data.

    A description that was saved earlier may not fit the data it is
    applied to. `resolve_sample_sets` ignores such edits; this says which.

    Args:
        description: The description to check.
        base: The sample sets of the data, indexed by sample set id.

    Returns:
        One message per problem, empty if there is none: an added sample
        set with the id of a sample set of the data, and a rename or
        recolour of a sample set that does not exist.

    Examples:
        >>> base = pd.DataFrame({"name": ["A"]}, index=[0])
        >>> description = SelectionDescription(
        ...     added_sets={0: ("B", "red")}, renamed={7: "C"}
        ... )
        >>> for message in edit_problems(description, base):
        ...     print(message)
        Added sample set 0 has the id of a sample set of the data and is \
ignored.
        Rename of unknown sample set 7 is ignored.
    """
    in_data = {int(key) for key in base.index}
    problems = [
        f"Added sample set {key} has the id of a sample set of the data "
        "and is ignored."
        for key in sorted(description.added_sets)
        if key in in_data
    ]
    known = in_data | set(description.added_sets)
    for label, edits in (
        ("Rename", description.renamed),
        ("Recolour", description.recolored),
    ):
        problems.extend(
            f"{label} of unknown sample set {key} is ignored."
            for key in sorted(edits)
            if key not in known
        )
    return problems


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


def link_table_highlight(
    highlight: Highlight, table: param.Parameterized
) -> Callable[[], None]:
    """Keep the selected rows of a table in step with a model.

    The table is a Panel `Tabulator` with remote pagination (or anything
    with the same parameters `value`, `selection`, `page` and
    `page_size`, and the property `current_view`). Its `value` is
    indexed by individual id. The selected rows show the highlighted
    individuals. A change of the model selects the rows and, when the
    change does not come from this table, goes to the page of the first
    highlighted row that the table shows. Choosing rows in the table sets
    the model.

    Highlighted individuals that the table does not show stay in the
    model when rows are chosen, as the user cannot see them. A table that
    gets a new `value` forgets its selection; the link then shows the
    model again instead of reporting the empty selection.

    Args:
        highlight: The model to link.
        table: The table to link; its `selection` holds row positions in
            `value`.

    Returns:
        Function that removes the link, to call before the table is
        replaced so that it stops reacting.
    """
    showing = False
    from_table = False
    seen_value = table.value

    def first_page() -> int | None:
        """Return the page of the first highlighted row, if it is shown."""
        view = table.current_view
        if view is None:
            return None
        rows = np.flatnonzero(view.index.isin(highlight.individuals))
        if len(rows) == 0:
            return None
        return int(rows[0]) // table.page_size + 1

    def show_highlight(go_to_page: bool) -> None:
        """Select the rows of the highlighted individuals."""
        nonlocal showing
        showing = True
        try:
            wanted = highlight.individuals
            positions = np.flatnonzero(table.value.index.isin(wanted))
            table.selection = [int(p) for p in positions]
            if go_to_page:
                page = first_page()
                if page is not None:
                    table.page = page
        finally:
            showing = False

    def update_table(event) -> None:
        show_highlight(go_to_page=not from_table)

    def update_model(event) -> None:
        nonlocal from_table
        if showing:
            return
        if table.value is not seen_value:
            # The table has a new value and has cleared its selection.
            return
        index = table.value.index
        chosen = {int(index[p]) for p in event.new if p < len(index)}
        hidden = set(highlight.individuals) - {int(i) for i in index}
        from_table = True
        try:
            highlight.set(chosen | hidden)
        finally:
            from_table = False

    def update_value(event) -> None:
        nonlocal seen_value
        seen_value = table.value
        show_highlight(go_to_page=False)

    show_highlight(go_to_page=True)
    model_watcher = highlight.param.watch(update_table, "individuals")
    selection_watcher = table.param.watch(update_model, "selection")
    value_watcher = table.param.watch(update_value, "value")

    def unlink() -> None:
        highlight.param.unwatch(model_watcher)
        table.param.unwatch(selection_watcher)
        table.param.unwatch(value_watcher)

    return unlink
