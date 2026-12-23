"""The selection of individuals and sample sets, with a change counter.

`Selection` holds the choices of the user as one `SelectionDescription`
and the two tables of the data (individuals and sample sets), which it
never writes to. The tables the application shows and plots are derived
from them by `resolve` and `resolve_sample_sets`, so every change goes
through a method of the model and is counted in `version`.

Pages must not watch `version`: a page that is not shown would draw on
every change. A page compares the version with the one it last drew when
it is shown instead.

This is a different thing from `Highlight`, which links plots that show the
same individuals and does not filter any analysis.
"""

import copy
import dataclasses
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
import param

from tseda.selection import (
    SelectionDescription,
    check_sample_set_name,
    check_unique_sample_set_names,
    colors_by_name,
    colors_of,
    edit_problems,
    individual_colors,
    individual_details,
    names_of,
    next_sample_set_id,
    node_colors,
    remove_sample_set,
    resolve,
    resolve_sample_sets,
    sample_set_names,
    sample_set_problems,
    sample_sets_of,
    sample_to_individual,
    selected_individual_nodes,
    unused_color,
)


def _copy_cell(cell):
    """Return a copy of a table cell that shares nothing mutable with it.

    Lists, dictionaries, sets, tuples and object arrays are copied
    recursively; numeric arrays are copied; everything else (numbers,
    strings, bytes) is immutable and returned as it is.
    """
    if isinstance(cell, list):
        return [_copy_cell(item) for item in cell]
    if isinstance(cell, dict):
        return {key: _copy_cell(value) for key, value in cell.items()}
    if isinstance(cell, tuple):
        return tuple(_copy_cell(item) for item in cell)
    if isinstance(cell, set):
        return set(cell)
    if isinstance(cell, np.ndarray):
        return copy.deepcopy(cell) if cell.dtype == object else cell.copy()
    return cell


def _copy_individuals(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of an individuals table that shares no mutable cells.

    `DataFrame.copy` does not copy the lists and arrays held in object
    columns (`nodes`, and `location` and `parents` of tskit individuals),
    so an edit of one of them would change both tables.
    """
    copy = table.copy()
    # Lists and arrays are only held by object columns. (`select_dtypes`
    # would also pick the string columns of pandas 3, and warns about it.)
    # By position, so that duplicate column labels work too.
    for position, dtype in enumerate(table.dtypes):
        if dtype == np.dtype("object"):
            copy.isetitem(position, table.iloc[:, position].map(_copy_cell))
    return copy


class Selection(param.Parameterized):
    """The choices of the user, applied to the individuals and sample sets.

    Args:
        individuals: One row per individual, indexed by individual id, with
            the columns `population` and `nodes` (see `resolve`). Copied.
        sample_sets: The sample sets of the data, one row per sample set,
            indexed by sample set id, with the columns `name`, `color` and
            `predefined`. Copied.
        palette: Colours for new sample sets, in order of preference.
        description: The choices to start from; none by default.

    Every method that changes the choices replaces the description. It
    raises `ValueError` and leaves the model as it was when the request is
    not valid (an unknown id, a blank or taken name). A request that
    changes nothing does not change `version` either, so two views that
    set each other cannot loop.

    Examples:
        >>> individuals = pd.DataFrame(
        ...     {"population": [0, 1], "nodes": [[0, 1], [2, 3]]}
        ... )
        >>> sets = pd.DataFrame(
        ...     {
        ...         "name": ["A", "B"],
        ...         "color": ["red", "blue"],
        ...         "predefined": [True, True],
        ...     }
        ... )
        >>> selection = Selection(individuals, sets, palette=["red", "blue"])
        >>> selection.choose_sets([1])
        >>> selection.sample_sets_of()
        {1: [2, 3]}
        >>> selection.version
        1
    """

    description = param.ClassSelector(
        class_=SelectionDescription,
        default=SelectionDescription(),
        constant=True,
        doc="The choices of the user; change it through the methods.",
    )
    version = param.Integer(
        default=0,
        constant=True,
        doc="Counts the changes of the description.",
    )

    def __init__(
        self,
        individuals: pd.DataFrame,
        sample_sets: pd.DataFrame,
        palette: Sequence[str] = (),
        description: SelectionDescription | None = None,
        **params,
    ):
        """Keep copies of the tables and start with the given choices."""
        super().__init__(**params)
        self._base_individuals = _copy_individuals(individuals)
        self._base_sample_sets = sample_sets.copy()
        self.palette = list(palette)
        self._resolved_individuals: pd.DataFrame | None = None
        self._resolved_sample_sets: pd.DataFrame | None = None
        if description is not None:
            with param.edit_constant(self):
                self.description = description
        check_unique_sample_set_names(self._sample_sets())

    # ------------------------------------------------------------------
    # The tables
    # ------------------------------------------------------------------

    @property
    def base_individuals(self) -> pd.DataFrame:
        """A copy of the individuals of the data, as given."""
        return _copy_individuals(self._base_individuals)

    @property
    def base_sample_sets(self) -> pd.DataFrame:
        """A copy of the sample sets of the data, as given."""
        return self._base_sample_sets.copy()

    def _individuals(self) -> pd.DataFrame:
        """Return the resolved individuals, kept until the next change."""
        if self._resolved_individuals is None:
            self._resolved_individuals = resolve(
                self.description, self._base_individuals
            )
        return self._resolved_individuals

    def _sample_sets(self) -> pd.DataFrame:
        """Return the resolved sample sets, kept until the next change."""
        if self._resolved_sample_sets is None:
            self._resolved_sample_sets = resolve_sample_sets(
                self.description, self._base_sample_sets
            )
        return self._resolved_sample_sets

    @property
    def individuals(self) -> pd.DataFrame:
        """The individuals with `sample_set_id` and `selected` resolved.

        A copy: it can be given to a widget that edits its value.
        """
        return _copy_individuals(self._individuals())

    @property
    def sample_sets(self) -> pd.DataFrame:
        """The sample sets table with the edits applied.

        A copy: it can be given to a widget that edits its value.
        """
        return self._sample_sets().copy()

    # ------------------------------------------------------------------
    # What the plots need
    # ------------------------------------------------------------------

    def sample_sets_of(
        self, only_selected: bool = True
    ) -> dict[int, list[int]]:
        """Return the sample nodes of each sample set.

        See `tseda.selection.sample_sets_of`.
        """
        return sample_sets_of(self._individuals(), only_selected)

    def sample2ind(self) -> dict[int, int]:
        """Return the individual that owns each sample node."""
        return sample_to_individual(self._individuals())

    def names(self) -> dict[int, str]:
        """Return the name of each sample set."""
        return sample_set_names(self._sample_sets())

    def names_of(self, sample_set_ids: Iterable[int]) -> dict[int, str]:
        """Return the name of the given sample sets.

        See `tseda.selection.names_of`: a set without a row is called
        "Set <id>".
        """
        return names_of(sample_set_ids, self._sample_sets())

    def colors_of(self, sample_set_ids: Iterable[int]) -> dict[str, str]:
        """Return the colour of the given sample sets, keyed by name.

        See `tseda.selection.colors_of`: a set without a row is called
        "Set <id>" and gets `NO_COLOR`.
        """
        return colors_of(sample_set_ids, self._sample_sets())

    def color_by_name(self) -> dict[str, str]:
        """Return the colour of each sample set, keyed by name."""
        return colors_by_name(self._sample_sets())

    def individual_details(self) -> pd.DataFrame:
        """Return the name, sample set and population of each individual.

        See `tseda.selection.individual_details`: these are the hover
        details of the plots.
        """
        return individual_details(self._individuals(), self._sample_sets())

    def individual_colors(self) -> pd.Series:
        """Return the colour of each selected individual."""
        return individual_colors(self._individuals(), self._sample_sets())

    def node_colors(self) -> dict[int, str]:
        """Return the colour of each sample node, by its sample set."""
        return node_colors(self._individuals(), self._sample_sets())

    def selected_nodes(self) -> list[int]:
        """Return the sample nodes of the selected individuals."""
        return selected_individual_nodes(self._individuals())

    def populated_sample_sets(self) -> list[int]:
        """Return the ids of the sample sets that have individuals.

        These are the sets to offer when the user chooses sample sets.
        Sets without individuals, such as a new one, are left out.

        Returns:
            Sorted sample set ids, including -1 for individuals without a
            population.
        """
        return sorted({int(i) for i in self._individuals().sample_set_id})

    def problems(self) -> list[str]:
        """List what stops the plots from naming and colouring the sets.

        Returns:
            Messages, empty if there is none: see `sample_set_problems`
            and `edit_problems`.
        """
        return sample_set_problems(
            self._individuals(), self._sample_sets()
        ) + edit_problems(self.description, self._base_sample_sets)

    def check(self) -> None:
        """Raise an error if `problems` finds any.

        Raises:
            ValueError: With one message per problem on its own line.
        """
        problems = self.problems()
        if problems:
            raise ValueError("\n".join(problems))

    # ------------------------------------------------------------------
    # Changing the choices
    # ------------------------------------------------------------------

    def set_description(self, description: SelectionDescription) -> None:
        """Replace all choices, for example with a saved description.

        Args:
            description: The new choices.

        Raises:
            Exception: Whatever an observer of `description` or `version`
                raises. The change has been made by then, and the exception
                has a note that says so; read `description` for the current
                choices (for example `added_sets` for the id of a new set).
        """
        if description == self.description:
            return
        # Forget the derived tables first, and tell the observers only when
        # the description, the version and the tables agree.
        self._resolved_individuals = None
        self._resolved_sample_sets = None
        try:
            with (
                param.parameterized.batch_call_watchers(self),
                param.edit_constant(self),
            ):
                self.description = description
                self.version = int(self.version) + 1
        except Exception as error:
            if self.description is description:
                error.add_note(
                    "The change was made before the observer failed: see "
                    "`description` for the current choices."
                )
            raise

    def _change(self, **changes) -> None:
        """Replace parts of the description."""
        self.set_description(dataclasses.replace(self.description, **changes))

    def _known_sample_sets(self) -> set[int]:
        """Return the ids of the sample sets that can be chosen or given."""
        in_table = {int(i) for i in self._sample_sets().index}
        in_use = {int(i) for i in self._individuals().sample_set_id}
        return in_table | in_use

    def _require_sample_set(self, sample_set_id: int) -> int:
        """Return the id, or raise if there is no such sample set."""
        if int(sample_set_id) not in self._known_sample_sets():
            raise ValueError(f"Unknown sample set {sample_set_id}.")
        return int(sample_set_id)

    def _require_individual(self, individual: int) -> int:
        """Return the id, or raise if there is no such individual."""
        if int(individual) not in self._base_individuals.index:
            raise ValueError(f"Unknown individual {individual}.")
        return int(individual)

    def choose_sets(self, chosen: Iterable[int]) -> None:
        """Select the individuals of the chosen sample sets only.

        Only the sample sets in `populated_sample_sets` are decided: the
        others keep the choice they had, so an empty set is still selected
        when individuals are moved into it later, and sets created later
        are selected.

        Args:
            chosen: Ids of the sample sets whose individuals are selected.
        """
        offered = set(self.populated_sample_sets())
        chosen_set = {int(i) for i in chosen}
        excluded = (self.description.excluded_sets - offered) | (
            offered - chosen_set
        )
        self._change(excluded_sets=frozenset(excluded))

    def reassign(self, population: int, sample_set_id: int) -> None:
        """Give the individuals of a population another sample set.

        Args:
            population: Id of a population of the data.
            sample_set_id: The sample set to move them to; the population's
                own id removes the reassignment.

        Raises:
            ValueError: If either id is unknown.
        """
        populations = {int(i) for i in self._base_individuals.population}
        if int(population) not in populations:
            raise ValueError(f"Unknown population {population}.")
        reassignments = dict(self.description.reassignments)
        if int(sample_set_id) == int(population):
            # Back to the default, also when no one is in that set now.
            reassignments.pop(int(population), None)
        else:
            reassignments[int(population)] = self._require_sample_set(
                sample_set_id
            )
        self._change(reassignments=reassignments)

    def assign(self, individual: int, sample_set_id: int) -> None:
        """Move one individual to a sample set.

        Args:
            individual: Id of the individual.
            sample_set_id: The sample set to move it to. The set its
                population gives it removes the assignment.

        Raises:
            ValueError: If either id is unknown.
        """
        key = self._require_individual(individual)
        without = dict(self.description.assignments)
        without.pop(key, None)
        baseline = resolve(
            dataclasses.replace(self.description, assignments=without),
            self._base_individuals,
        )
        if int(baseline.sample_set_id[key]) == int(sample_set_id):
            # Back to the default, also when no one is in that set now.
            assignments = without
        else:
            target = self._require_sample_set(sample_set_id)
            assignments = {**without, key: target}
        self._change(assignments=assignments)

    def override(self, individual: int, selected: bool | None) -> None:
        """Select or deselect one individual, whatever the sample sets say.

        Args:
            individual: Id of the individual.
            selected: `True` or `False` to force it, `None` to follow the
                sample sets again.

        Raises:
            ValueError: If the individual is unknown.
        """
        key = self._require_individual(individual)
        overrides = dict(self.description.overrides)
        if selected is None:
            overrides.pop(key, None)
        else:
            overrides[key] = bool(selected)
        self._change(overrides=overrides)

    def clear_overrides(self) -> None:
        """Let the sample sets decide which individuals are selected."""
        self._change(overrides={})

    def restore(self) -> None:
        """Put every individual back in the sample set of its population.

        This clears the reassignments and assignments. Added sample sets,
        edits of sample sets and overrides are kept.
        """
        self._change(reassignments={}, assignments={})

    def add_sample_set(self, name: str, color: str | None = None) -> int:
        """Add a sample set.

        Args:
            name: The name; leading and trailing spaces are removed.
            color: The colour; the first unused colour of the palette by
                default.

        Returns:
            The id of the new sample set.

        Raises:
            ValueError: If the name is blank or taken, or there is no
                colour to give.
            Exception: Whatever an observer raises. The set has been added
                by then (see `set_description`).
        """
        clean = check_sample_set_name(name, self._sample_sets())
        if color is None:
            color = unused_color(self._sample_sets().color, self.palette)
        key = next_sample_set_id(self._base_sample_sets, self.description)
        added = {**self.description.added_sets, key: (clean, color)}
        self._change(added_sets=added)
        return key

    def rename_sample_set(self, sample_set_id: int, name: str) -> None:
        """Rename a sample set.

        Args:
            sample_set_id: Id of the sample set.
            name: The new name.

        Raises:
            ValueError: If there is no such set, or the name is blank or
                used by another set.
        """
        key = int(sample_set_id)
        sets = self._sample_sets()
        if key not in sets.index:
            raise ValueError(f"Unknown sample set {sample_set_id}.")
        clean = check_sample_set_name(name, sets, ignoring=key)
        if clean == sets["name"][key]:
            return
        self._change(renamed={**self.description.renamed, key: clean})

    def recolor_sample_set(self, sample_set_id: int, color: str) -> None:
        """Change the colour of a sample set.

        Args:
            sample_set_id: Id of the sample set.
            color: The new colour.

        Raises:
            ValueError: If there is no such set or the colour is blank.
        """
        key = int(sample_set_id)
        sets = self._sample_sets()
        if key not in sets.index:
            raise ValueError(f"Unknown sample set {sample_set_id}.")
        if not color.strip():
            raise ValueError("The colour is empty.")
        if color == sets["color"][key]:
            return
        self._change(recolored={**self.description.recolored, key: color})

    def remove_sample_set(self, sample_set_id: int) -> None:
        """Remove a sample set that was added.

        Its individuals go back to the sample set of their population.

        Args:
            sample_set_id: Id of an added sample set.

        Raises:
            ValueError: If the set is one of the data or was not added.
        """
        self.set_description(
            remove_sample_set(
                self.description, int(sample_set_id), self._base_sample_sets
            )
        )
