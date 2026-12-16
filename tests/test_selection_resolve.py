"""Tests for the selection description and `resolve`."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from tseda.selection import (
    SelectionDescription,
    resolve,
    sample_set_problems,
    sample_sets_of,
)

# id  nodes    population
# 10  [0, 1]   1
# 11  [2, 3]   0
# 12  [4, 5]   1
# 13  [6, 7]   -1    (no population)
# 14  []       2     (no nodes)


@pytest.fixture
def individuals():
    return pd.DataFrame(
        {
            "nodes": [[0, 1], [2, 3], [4, 5], [6, 7], []],
            "population": np.array([1, 0, 1, -1, 2], dtype=np.int32),
            "name": ["a", "b", "c", "d", "e"],
            # Ignored by resolve: set to values that would show up.
            "sample_set_id": [9, 9, 9, 9, 9],
            "selected": [False] * 5,
        },
        index=pd.Index([10, 11, 12, 13, 14], name="id"),
    )


def ids(resolved):
    return resolved.sample_set_id.tolist()


def selected(resolved):
    return resolved.index[resolved.selected].tolist()


def test_the_default_selects_everyone_in_the_set_of_their_population(
    individuals,
):
    resolved = resolve(SelectionDescription(), individuals)
    assert ids(resolved) == [1, 0, 1, -1, 2]
    assert selected(resolved) == [10, 11, 12, 13, 14]


def test_excluded_sets_deselect_the_individuals_in_those_sets(individuals):
    resolved = resolve(SelectionDescription(excluded_sets=[0, 2]), individuals)
    assert selected(resolved) == [10, 12, 13]


def test_excluding_every_set_selects_nobody(individuals):
    description = SelectionDescription(excluded_sets=[-1, 0, 1, 2])
    assert selected(resolve(description, individuals)) == []


def test_a_set_that_is_not_excluded_is_selected_also_when_it_is_new(
    individuals,
):
    # Set 7 did not exist when the user excluded set 0.
    description = SelectionDescription(
        excluded_sets=[0], assignments={11: 7, 14: 7}
    )
    resolved = resolve(description, individuals)
    assert ids(resolved) == [1, 7, 1, -1, 7]
    assert selected(resolved) == [10, 11, 12, 13, 14]


def test_a_reassignment_moves_the_individuals_of_a_population(individuals):
    description = SelectionDescription(reassignments={1: 0})
    resolved = resolve(description, individuals)
    assert ids(resolved) == [0, 0, 0, -1, 2]
    assert resolved.population.tolist() == [1, 0, 1, -1, 2]


def test_excluded_sets_refer_to_the_ids_after_reassignment(individuals):
    description = SelectionDescription(
        excluded_sets=[-1, 1, 2], reassignments={1: 0}
    )
    assert selected(resolve(description, individuals)) == [10, 11, 12]
    # Excluding the old id does not deselect the moved individuals.
    description = SelectionDescription(excluded_sets=[1], reassignments={1: 0})
    assert selected(resolve(description, individuals)) == [
        10,
        11,
        12,
        13,
        14,
    ]


def test_reassignments_do_not_chain(individuals):
    # Population 1 goes to 0 and population 0 to 2: nobody moves twice.
    description = SelectionDescription(reassignments={1: 0, 0: 2})
    assert ids(resolve(description, individuals)) == [0, 2, 0, -1, 2]


def test_a_reassignment_to_an_id_nobody_has_is_allowed(individuals):
    description = SelectionDescription(reassignments={2: 7})
    assert ids(resolve(description, individuals)) == [1, 0, 1, -1, 7]


def test_a_reassignment_of_a_population_nobody_has_changes_nothing(
    individuals,
):
    description = SelectionDescription(reassignments={42: 0})
    assert ids(resolve(description, individuals)) == [1, 0, 1, -1, 2]


def test_an_assignment_moves_one_individual(individuals):
    description = SelectionDescription(assignments={12: 0})
    resolved = resolve(description, individuals)
    assert ids(resolved) == [1, 0, 0, -1, 2]
    assert resolved.population.tolist() == [1, 0, 1, -1, 2]


def test_an_assignment_wins_over_a_reassignment_of_the_population(individuals):
    description = SelectionDescription(
        reassignments={1: 0}, assignments={12: 5}
    )
    assert ids(resolve(description, individuals)) == [0, 0, 5, -1, 2]


def test_an_assignment_can_move_an_individual_out_of_no_population(
    individuals,
):
    description = SelectionDescription(assignments={13: 0})
    assert ids(resolve(description, individuals)) == [1, 0, 1, 0, 2]


def test_an_assignment_of_an_unknown_individual_is_ignored(individuals):
    description = SelectionDescription(assignments={99: 0})
    assert ids(resolve(description, individuals)) == [1, 0, 1, -1, 2]


def test_excluded_sets_refer_to_the_ids_after_assignment(individuals):
    description = SelectionDescription(excluded_sets=[0], assignments={10: 0})
    assert selected(resolve(description, individuals)) == [12, 13, 14]


def test_no_assignments_keep_the_sets_of_the_populations(individuals):
    moved = SelectionDescription(assignments={12: 0})
    cleared = dataclasses.replace(moved, assignments={})
    assert ids(resolve(cleared, individuals)) == [1, 0, 1, -1, 2]


def test_no_reassignments_restore_the_populations(individuals):
    moved = SelectionDescription(reassignments={1: 0})
    restored = dataclasses.replace(moved, reassignments={})
    assert ids(resolve(restored, individuals)) == [1, 0, 1, -1, 2]


def test_an_override_wins_over_the_excluded_sets(individuals):
    description = SelectionDescription(
        excluded_sets=[-1, 0, 2], overrides={10: False, 11: True}
    )
    assert selected(resolve(description, individuals)) == [11, 12]


def test_overrides_stay_when_the_excluded_sets_change(individuals):
    description = SelectionDescription(
        excluded_sets=[-1, 0, 2], overrides={11: True}
    )
    other = dataclasses.replace(description, excluded_sets=frozenset([-1, 1]))
    assert selected(resolve(description, individuals)) == [10, 11, 12]
    assert selected(resolve(other, individuals)) == [11, 14]


def test_an_override_of_an_unknown_individual_is_ignored(individuals):
    description = SelectionDescription(overrides={99: True, 10: False})
    assert selected(resolve(description, individuals)) == [11, 12, 13, 14]


def test_the_input_is_not_changed(individuals):
    before = individuals.copy(deep=True)
    description = SelectionDescription(
        excluded_sets=[0],
        reassignments={1: 0},
        assignments={11: 3},
        overrides={10: False},
    )
    resolve(description, individuals)
    pd.testing.assert_frame_equal(individuals, before)


def test_the_other_columns_the_index_and_the_order_are_kept(individuals):
    resolved = resolve(SelectionDescription(excluded_sets=[1]), individuals)
    assert resolved.index.tolist() == [10, 11, 12, 13, 14]
    assert resolved.index.name == "id"
    assert resolved.name.tolist() == ["a", "b", "c", "d", "e"]
    assert list(resolved.columns) == list(individuals.columns)


def test_the_columns_are_added_when_the_input_has_none(individuals):
    plain = individuals[["nodes", "population"]]
    resolved = resolve(SelectionDescription(), plain)
    assert list(resolved.columns) == [
        "nodes",
        "population",
        "sample_set_id",
        "selected",
    ]


def test_the_types_of_the_columns(individuals):
    description = SelectionDescription(
        excluded_sets=[1],
        reassignments={2: 5},
        assignments={11: 4},
        overrides={11: True},
    )
    resolved = resolve(description, individuals)
    assert resolved.selected.dtype == bool
    assert resolved.sample_set_id.dtype == individuals.population.dtype


def test_an_empty_table_resolves_to_an_empty_table(individuals):
    description = SelectionDescription(
        excluded_sets=[1],
        reassignments={2: 5},
        assignments={11: 4},
        overrides={11: True},
    )
    resolved = resolve(description, individuals.iloc[:0])
    assert len(resolved) == 0
    assert resolved.selected.dtype == bool


def test_the_result_can_be_given_to_the_other_selection_functions(individuals):
    description = SelectionDescription(
        excluded_sets=[-1, 2], reassignments={1: 0}
    )
    result = sample_sets_of(resolve(description, individuals))
    assert result == {0: [0, 1, 2, 3, 4, 5]}


def test_the_description_copies_what_it_is_given():
    excluded = [1, 2]
    reassignments = {1: 0}
    assignments = {7: 3}
    overrides = {5: True}
    description = SelectionDescription(
        excluded, reassignments, assignments, overrides
    )
    excluded.append(3)
    reassignments[2] = 9
    assignments[8] = 4
    overrides[6] = False
    assert description.excluded_sets == frozenset([1, 2])
    assert description.reassignments == {1: 0}
    assert description.assignments == {7: 3}
    assert description.overrides == {5: True}


def test_the_description_accepts_numpy_integers():
    description = SelectionDescription(
        excluded_sets=np.array([1, 2]),
        reassignments={np.int32(1): np.int64(0)},
        assignments={np.int64(7): np.int32(3)},
        overrides={np.int64(5): np.bool_(True)},
    )
    assert all(type(i) is int for i in description.excluded_sets)
    assert description.reassignments == {1: 0}
    assert description.assignments == {7: 3}
    assert description.overrides == {5: True}
    assert type(description.overrides[5]) is bool


def test_the_default_description_excludes_nothing():
    description = SelectionDescription()
    assert description.excluded_sets == frozenset()
    assert description.reassignments == {}
    assert description.assignments == {}
    assert description.overrides == {}


def test_the_description_cannot_be_assigned_to():
    description = SelectionDescription()
    with pytest.raises(dataclasses.FrozenInstanceError):
        description.excluded_sets = frozenset([1])  # type: ignore[misc]


# ---------------------------------------------------------------------------
# sample_set_problems
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_sets():
    return pd.DataFrame(
        {"name": ["A", "B", "C"]},
        index=pd.Index([0, 1, 2], name="sample_set_id"),
    )


def test_there_are_no_problems_when_all_used_sets_are_named(
    individuals, sample_sets
):
    resolved = resolve(
        SelectionDescription(excluded_sets=[-1, 2]), individuals
    )
    assert sample_set_problems(resolved, sample_sets) == []


def test_a_used_set_without_a_row_is_reported(individuals, sample_sets):
    resolved = resolve(SelectionDescription(), individuals)
    assert sample_set_problems(resolved, sample_sets) == [
        "Sample set -1 has selected samples but is not in the "
        "sample sets table."
    ]


def test_a_set_that_is_not_selected_or_has_no_nodes_is_not_in_use(
    individuals, sample_sets
):
    # -1 is excluded; 2 is not, but its only individual has no nodes.
    sample_sets = sample_sets.drop(2)
    resolved = resolve(
        SelectionDescription(excluded_sets=[-1, 1]), individuals
    )
    assert sample_set_problems(resolved, sample_sets) == []


def test_sets_with_the_same_name_are_reported_once(individuals, sample_sets):
    sample_sets["name"] = ["A", "A", "A"]
    resolved = resolve(
        SelectionDescription(excluded_sets=[-1, 2]), individuals
    )
    assert sample_set_problems(resolved, sample_sets) == [
        "Sample sets 0, 1 share the name 'A'."
    ]


def test_equal_names_of_sets_that_are_not_in_use_are_ignored(
    individuals, sample_sets
):
    sample_sets["name"] = ["A", "B", "B"]
    resolved = resolve(
        SelectionDescription(excluded_sets=[-1, 2]), individuals
    )
    assert sample_set_problems(resolved, sample_sets) == []


def test_a_reassignment_can_remove_a_problem(individuals, sample_sets):
    description = SelectionDescription(
        excluded_sets=[2], reassignments={-1: 0}
    )
    resolved = resolve(description, individuals)
    assert sample_set_problems(resolved, sample_sets) == []


def test_the_description_is_read_only():
    description = SelectionDescription(
        reassignments={1: 0},
        assignments={2: 0},
        overrides={3: True},
        added_sets={4: ("new", "#4")},
        renamed={4: "x"},
        recolored={4: "#x"},
    )
    for mapping in (
        description.reassignments,
        description.assignments,
        description.overrides,
        description.added_sets,
        description.renamed,
        description.recolored,
    ):
        with pytest.raises(TypeError):
            mapping[99] = 1  # type: ignore[index]


def test_the_description_can_be_copied_and_pickled():
    import copy
    import pickle

    description = SelectionDescription(
        excluded_sets=[1],
        reassignments={1: 0},
        assignments={2: 0},
        overrides={3: True},
        added_sets={4: ("new", "#4")},
        renamed={4: "x"},
        recolored={4: "#x"},
    )
    for other in (
        copy.copy(description),
        copy.deepcopy(description),
        pickle.loads(pickle.dumps(description)),
    ):
        assert other == description
        with pytest.raises(TypeError):
            other.overrides[1] = True  # type: ignore[index]


def test_the_description_can_be_exported_with_asdict():
    description = SelectionDescription(
        excluded_sets=[1],
        reassignments={1: 0},
        added_sets={4: ("new", "#4")},
    )
    exported = dataclasses.asdict(description)
    assert exported["reassignments"] == {1: 0}
    assert exported["added_sets"] == {4: ("new", "#4")}
    assert exported["excluded_sets"] == frozenset([1])


def test_the_mappings_can_be_written_as_json():
    import json

    description = SelectionDescription(overrides={3: True})
    assert json.loads(json.dumps(description.overrides)) == {"3": True}


def test_no_method_of_a_mapping_of_the_description_changes_it():
    mapping = SelectionDescription(overrides={3: True}).overrides
    with pytest.raises(TypeError):
        mapping.update({4: False})  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        mapping.pop(3)  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        mapping.setdefault(5, True)  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        mapping.clear()  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        del mapping[3]  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        mapping |= {4: False}  # type: ignore[assignment]
    assert mapping == {3: True}
    assert mapping.copy() == {3: True}


def test_a_copy_of_a_mapping_of_the_description_can_be_edited():
    description = SelectionDescription(overrides={3: True})
    exported = dataclasses.asdict(description)["overrides"]
    with pytest.raises(TypeError):
        exported[4] = False
    editable = exported.copy()
    editable[4] = False
    assert editable == {3: True, 4: False}
    assert description.overrides == {3: True}
