"""Tests for the Selection model."""

import warnings

import numpy as np
import pandas as pd
import pytest

from tseda import selection as functions
from tseda.selection import SelectionDescription
from tseda.selection_model import Selection, _copy_individuals

# id  nodes    population
# 10  [0, 1]   1
# 11  [2, 3]   0
# 12  [4, 5]   1
# 13  [6, 7]   -1    (no population)
# 14  [8]      2
#
# Sample sets: 0 = A, 1 = B, 2 = C. Set 3 will be added by tests.

PALETTE = ["#a", "#b", "#c", "#d", "#e"]


@pytest.fixture
def individuals():
    return pd.DataFrame(
        {
            "nodes": [[0, 1], [2, 3], [4, 5], [6, 7], [8]],
            "population": [1, 0, 1, -1, 2],
            "sample_set_id": [1, 0, 1, -1, 2],
            "selected": True,
        },
        index=pd.Index([10, 11, 12, 13, 14], name="id"),
    )


@pytest.fixture
def sample_sets():
    return pd.DataFrame(
        {
            "name": ["A", "B", "C"],
            "color": ["#a", "#b", "#c"],
            "predefined": [True, True, True],
        },
        index=pd.Index([0, 1, 2], name="sample_set_id"),
    )


@pytest.fixture
def selection(individuals, sample_sets):
    return Selection(individuals, sample_sets, palette=PALETTE)


def selected(selection):
    table = selection.individuals
    return table.index[table.selected].tolist()


def ids(selection):
    return selection.individuals.sample_set_id.tolist()


class Counter:
    """Count the changes of a selection."""

    def __init__(self, selection):
        self.count = 0
        selection.param.watch(self._seen, "version")

    def _seen(self, event):
        self.count += 1


# ---------------------------------------------------------------------------
# The start and the derived tables
# ---------------------------------------------------------------------------


def test_at_the_start_everyone_is_selected_in_the_set_of_their_population(
    selection,
):
    assert selection.version == 0
    assert selection.description == SelectionDescription()
    assert ids(selection) == [1, 0, 1, -1, 2]
    assert selected(selection) == [10, 11, 12, 13, 14]
    assert selection.sample_sets.name.tolist() == ["A", "B", "C"]


def test_the_tables_given_are_copied_and_never_written(
    individuals, sample_sets
):
    before = individuals.copy(deep=True), sample_sets.copy(deep=True)
    selection = Selection(individuals, sample_sets, palette=PALETTE)
    individuals.loc[10, "population"] = 99
    sample_sets.loc[0, "name"] = "changed"
    selection.reassign(1, 0)
    selection.add_sample_set("D")
    selection.override(10, False)
    assert selection.base_individuals.population[10] == 1
    assert selection.base_sample_sets.name[0] == "A"
    assert before[0].population[10] == 1


def test_the_tables_returned_are_copies(selection):
    table = selection.individuals
    table.loc[10, "selected"] = False
    sets = selection.sample_sets
    sets.loc[0, "name"] = "changed"
    base = selection.base_individuals
    base.loc[10, "population"] = 99
    assert selected(selection) == [10, 11, 12, 13, 14]
    assert selection.sample_sets.name[0] == "A"
    assert selection.base_individuals.population[10] == 1


def test_the_derived_values_agree_with_the_functions(selection):
    selection.reassign(1, 0)
    selection.override(14, False)
    individuals = selection.individuals
    sets = selection.sample_sets
    assert selection.sample_sets_of() == functions.sample_sets_of(individuals)
    assert selection.sample_sets_of(False) == functions.sample_sets_of(
        individuals, False
    )
    assert selection.sample2ind() == functions.sample_to_individual(
        individuals
    )
    assert selection.names() == functions.sample_set_names(sets)
    assert selection.color_by_name() == functions.colors_by_name(sets)
    ids = list(selection.sample_sets_of())[:2]
    assert selection.names_of(ids) == functions.names_of(ids, sets)
    assert selection.colors_of(ids) == functions.colors_of(ids, sets)
    pd.testing.assert_series_equal(
        selection.individual_colors(),
        functions.individual_colors(individuals, sets),
    )
    assert selection.node_colors() == functions.node_colors(individuals, sets)
    assert selection.selected_nodes() == [0, 1, 2, 3, 4, 5, 6, 7]


def test_populated_sample_sets_leave_out_sets_without_individuals(selection):
    assert selection.populated_sample_sets() == [-1, 0, 1, 2]
    selection.add_sample_set("D")
    assert selection.populated_sample_sets() == [-1, 0, 1, 2]
    selection.assign(10, 3)
    assert selection.populated_sample_sets() == [-1, 0, 1, 2, 3]
    selection.reassign(2, 0)
    assert selection.populated_sample_sets() == [-1, 0, 1, 3]


def test_two_selections_do_not_share_state(individuals, sample_sets):
    first = Selection(individuals, sample_sets, palette=PALETTE)
    second = Selection(individuals, sample_sets, palette=PALETTE)
    first.add_sample_set("D")
    first.override(10, False)
    assert second.version == 0
    assert second.description == SelectionDescription()
    assert len(second.sample_sets) == 3


# ---------------------------------------------------------------------------
# The change counter
# ---------------------------------------------------------------------------


def test_a_change_counts_once_and_notifies_once(selection):
    counter = Counter(selection)
    selection.override(10, False)
    assert selection.version == 1
    assert counter.count == 1


def test_a_request_that_changes_nothing_does_not_count(selection):
    selection.choose_sets([-1, 0, 1, 2])
    selection.clear_overrides()
    selection.restore()
    selection.reassign(1, 1)
    selection.override(10, None)
    selection.assign(10, 1)
    assert selection.version == 0


def test_setting_the_same_choice_twice_counts_once(selection):
    counter = Counter(selection)
    selection.choose_sets([0])
    selection.choose_sets([0])
    assert counter.count == 1


def test_the_description_and_the_version_cannot_be_assigned(selection):
    with pytest.raises(TypeError):
        selection.version = 5
    with pytest.raises(TypeError):
        selection.description = SelectionDescription()


def test_a_refused_request_changes_nothing(selection):
    counter = Counter(selection)
    with pytest.raises(ValueError, match="already in use"):
        selection.add_sample_set("A")
    with pytest.raises(ValueError, match="Unknown sample set"):
        selection.reassign(1, 99)
    assert selection.version == 0
    assert counter.count == 0
    assert selection.description == SelectionDescription()


def test_set_description_replaces_all_choices(selection):
    saved = SelectionDescription(excluded_sets=[0], overrides={10: False})
    counter = Counter(selection)
    selection.set_description(saved)
    assert selection.description == saved
    assert selected(selection) == [12, 13, 14]
    assert counter.count == 1
    selection.set_description(saved)
    assert counter.count == 1


def test_the_start_description_can_be_given(individuals, sample_sets):
    saved = SelectionDescription(excluded_sets=[1])
    selection = Selection(
        individuals, sample_sets, palette=PALETTE, description=saved
    )
    assert selection.version == 0
    assert selected(selection) == [11, 13, 14]


# ---------------------------------------------------------------------------
# Choosing sample sets
# ---------------------------------------------------------------------------


def test_choose_sets_selects_the_individuals_of_those_sets(selection):
    selection.choose_sets([1, -1])
    assert selected(selection) == [10, 12, 13]


def test_choosing_no_sets_selects_nobody(selection):
    selection.choose_sets([])
    assert selected(selection) == []


def test_ids_that_are_not_offered_are_ignored(selection):
    selection.choose_sets([0, 99])
    assert selected(selection) == [11]


def test_a_new_set_is_selected_after_sets_were_chosen(selection):
    selection.choose_sets([0])
    selection.add_sample_set("D")
    selection.assign(12, 3)
    assert selected(selection) == [11, 12]


def test_an_empty_set_keeps_its_choice_when_other_sets_are_chosen(selection):
    selection.add_sample_set("D")  # empty, not offered
    selection.choose_sets([0])
    selection.assign(12, 3)
    assert 12 in selected(selection)


def test_a_set_that_became_empty_keeps_its_exclusion(selection):
    selection.choose_sets([0])  # sets 1, 2 and -1 are excluded
    selection.reassign(1, 0)  # nobody is left in set 1
    selection.choose_sets([0])
    selection.restore()
    assert selected(selection) == [11]


def test_choosing_again_can_select_sets_that_were_excluded(selection):
    selection.choose_sets([0])
    selection.choose_sets([0, 1])
    assert selected(selection) == [10, 11, 12]


def test_the_choice_refers_to_the_sets_after_a_reassignment(selection):
    selection.reassign(1, 0)
    selection.choose_sets([0])
    assert selected(selection) == [10, 11, 12]


# ---------------------------------------------------------------------------
# Reassigning, assigning, overriding, restoring
# ---------------------------------------------------------------------------


def test_reassign_moves_a_population(selection):
    selection.reassign(1, 0)
    assert ids(selection) == [0, 0, 0, -1, 2]


def test_reassigning_to_its_own_id_removes_the_reassignment(selection):
    selection.reassign(1, 0)
    selection.reassign(1, 1)
    assert selection.description.reassignments == {}
    assert selection.version == 2


def test_reassign_to_an_individual_without_a_population_set_is_allowed(
    selection,
):
    selection.reassign(0, -1)
    assert ids(selection) == [1, -1, 1, -1, 2]


def test_reassign_refuses_unknown_ids(selection):
    with pytest.raises(ValueError, match="population"):
        selection.reassign(42, 0)
    with pytest.raises(ValueError, match="Unknown sample set"):
        selection.reassign(1, 42)


def test_assign_moves_one_individual(selection):
    selection.assign(12, 0)
    assert ids(selection) == [1, 0, 0, -1, 2]


def test_assigning_what_the_population_gives_removes_the_assignment(
    selection,
):
    selection.assign(12, 0)
    selection.assign(12, 1)
    assert selection.description.assignments == {}


def test_assigning_what_the_reassignment_gives_removes_the_assignment(
    selection,
):
    selection.reassign(1, 0)
    selection.assign(12, 2)
    assert selection.description.assignments == {12: 2}
    selection.assign(12, 0)
    assert selection.description.assignments == {}


def test_assign_refuses_unknown_ids(selection):
    with pytest.raises(ValueError, match="individual"):
        selection.assign(99, 0)
    with pytest.raises(ValueError, match="Unknown sample set"):
        selection.assign(10, 99)


def test_override_forces_an_individual_in_or_out(selection):
    selection.choose_sets([0])
    selection.override(10, True)
    selection.override(11, False)
    assert selected(selection) == [10]
    selection.override(10, None)
    assert selected(selection) == []


def test_overrides_stay_when_the_choice_changes(selection):
    selection.override(10, False)
    selection.choose_sets([0, 1])
    assert 10 not in selected(selection)


def test_clear_overrides_returns_to_the_choice_of_sets(selection):
    selection.choose_sets([0])
    selection.override(10, True)
    selection.override(11, False)
    selection.clear_overrides()
    assert selected(selection) == [11]


def test_override_refuses_an_unknown_individual(selection):
    with pytest.raises(ValueError, match="individual"):
        selection.override(99, True)


def test_restore_puts_individuals_back_but_keeps_the_rest(selection):
    selection.reassign(1, 0)
    selection.assign(14, 0)
    selection.override(10, False)
    selection.add_sample_set("D")
    selection.restore()
    assert ids(selection) == [1, 0, 1, -1, 2]
    assert 10 not in selected(selection)
    assert 3 in selection.sample_sets.index


# ---------------------------------------------------------------------------
# Editing the sample sets
# ---------------------------------------------------------------------------


def test_add_sample_set_gives_the_next_id_and_an_unused_colour(selection):
    key = selection.add_sample_set("  D  ")
    assert key == 3
    row = selection.sample_sets.loc[3]
    assert row["name"] == "D"
    assert row.color == "#d"
    assert not row.predefined
    assert selection.names()[3] == "D"


def test_add_sample_set_with_a_colour(selection):
    selection.add_sample_set("D", color="#123")
    assert selection.sample_sets.color[3] == "#123"


def test_successive_sets_get_successive_ids_and_colours(selection):
    first = selection.add_sample_set("D")
    second = selection.add_sample_set("E")
    assert (first, second) == (3, 4)
    assert selection.sample_sets.color.tolist()[-2:] == ["#d", "#e"]


def test_add_sample_set_refuses_blank_and_taken_names(selection):
    with pytest.raises(ValueError, match="empty"):
        selection.add_sample_set("  ")
    with pytest.raises(ValueError, match="already in use"):
        selection.add_sample_set("B")


def test_add_sample_set_without_a_palette_needs_a_colour(
    individuals, sample_sets
):
    selection = Selection(individuals, sample_sets)
    with pytest.raises(ValueError, match="no colours"):
        selection.add_sample_set("D")
    assert selection.add_sample_set("D", color="#1") == 3


def test_rename_a_sample_set(selection):
    selection.rename_sample_set(1, " Bee ")
    assert selection.names()[1] == "Bee"
    assert selection.color_by_name()["Bee"] == "#b"


def test_a_set_can_be_renamed_to_its_own_name_without_a_change(selection):
    selection.rename_sample_set(1, "B")
    assert selection.version == 0


def test_rename_refuses_taken_names_and_unknown_sets(selection):
    with pytest.raises(ValueError, match="already in use"):
        selection.rename_sample_set(1, "A")
    with pytest.raises(ValueError, match="Unknown sample set"):
        selection.rename_sample_set(42, "X")
    with pytest.raises(ValueError, match="empty"):
        selection.rename_sample_set(1, "")


def test_recolor_a_sample_set(selection):
    selection.recolor_sample_set(0, "#999")
    assert selection.sample_sets.color[0] == "#999"
    selection.recolor_sample_set(0, "#999")
    assert selection.version == 1


def test_recolor_refuses_blank_colours_and_unknown_sets(selection):
    with pytest.raises(ValueError, match="empty"):
        selection.recolor_sample_set(0, " ")
    with pytest.raises(ValueError, match="Unknown sample set"):
        selection.recolor_sample_set(42, "#1")


def test_remove_an_added_set_moves_its_individuals_back(selection):
    key = selection.add_sample_set("D")
    selection.assign(12, key)
    selection.reassign(2, key)
    assert ids(selection)[2] == key
    selection.remove_sample_set(key)
    assert ids(selection) == [1, 0, 1, -1, 2]
    assert key not in selection.sample_sets.index


def test_remove_refuses_sets_of_the_data_and_unknown_sets(selection):
    with pytest.raises(ValueError, match="cannot be removed"):
        selection.remove_sample_set(1)
    with pytest.raises(ValueError, match="cannot be removed"):
        selection.remove_sample_set(42)
    assert selection.version == 0


# ---------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------


def test_individuals_without_a_population_are_reported(selection):
    assert selection.problems() == [
        "Sample set -1 has selected samples but is not in the "
        "sample sets table."
    ]
    with pytest.raises(ValueError, match="Sample set -1"):
        selection.check()


def test_check_passes_when_there_is_no_problem(selection):
    selection.choose_sets([0, 1, 2])
    assert selection.problems() == []
    selection.check()


def test_check_lists_every_problem_on_its_own_line(selection):
    selection.set_description(
        SelectionDescription(added_sets={1: ("clash", "#1")}, renamed={9: "x"})
    )
    with pytest.raises(ValueError, match="Sample set -1") as error:
        selection.check()
    assert str(error.value).splitlines() == [
        "Sample set -1 has selected samples but is not in the "
        "sample sets table.",
        "Added sample set 1 has the id of a sample set of the data and is "
        "ignored.",
        "Rename of unknown sample set 9 is ignored.",
    ]


def test_shared_names_are_reported_after_a_rename_in_a_saved_description(
    selection,
):
    selection.set_description(
        SelectionDescription(excluded_sets=[-1], renamed={1: "A"})
    )
    assert selection.problems() == ["Sample sets 0, 1 share the name 'A'."]


# ---------------------------------------------------------------------------
# Nothing is shared with the caller or between selections
# ---------------------------------------------------------------------------


def test_the_nodes_of_the_input_are_copied(individuals, sample_sets):
    selection = Selection(individuals, sample_sets, palette=PALETTE)
    individuals.at[10, "nodes"].append(99)
    assert selection.selected_nodes()[:2] == [0, 1]
    assert 99 not in selection.sample2ind()


def test_the_nodes_of_the_tables_returned_are_copies(selection):
    selection.individuals.at[10, "nodes"].append(99)
    selection.base_individuals.at[10, "nodes"].append(98)
    assert selection.sample_sets_of()[1] == [0, 1, 4, 5]
    assert selection.individuals.at[10, "nodes"] == [0, 1]
    assert selection.base_individuals.at[10, "nodes"] == [0, 1]


def test_nodes_held_in_arrays_are_copied_too(individuals, sample_sets):
    individuals["nodes"] = [np.array(n) for n in individuals.nodes]
    selection = Selection(individuals, sample_sets, palette=PALETTE)
    individuals.at[10, "nodes"][0] = 99
    returned = selection.individuals
    returned.at[11, "nodes"][0] = 98
    assert selection.sample_sets_of()[1] == [0, 1, 4, 5]
    assert selection.sample_sets_of()[0] == [2, 3]


def test_selections_made_from_the_same_input_share_no_nodes(
    individuals, sample_sets
):
    first = Selection(individuals, sample_sets, palette=PALETTE)
    second = Selection(individuals, sample_sets, palette=PALETTE)
    first.individuals.at[10, "nodes"].append(99)
    assert second.selected_nodes() == [0, 1, 2, 3, 4, 5, 6, 7, 8]


def test_a_description_that_is_given_cannot_be_changed_from_outside(
    individuals, sample_sets
):
    saved = SelectionDescription(overrides={10: True})
    selection = Selection(
        individuals, sample_sets, palette=PALETTE, description=saved
    )
    with pytest.raises(TypeError):
        saved.overrides[10] = False  # type: ignore[index]
    with pytest.raises(TypeError):
        selection.description.overrides[10] = False  # type: ignore[index]
    assert selection.description.overrides == {10: True}


def test_the_description_of_the_model_is_never_changed_in_place(selection):
    before = selection.description
    selection.override(10, False)
    assert before.overrides == {}
    assert selection.description.overrides == {10: False}


# ---------------------------------------------------------------------------
# What observers see
# ---------------------------------------------------------------------------


def test_an_observer_of_the_description_sees_the_new_tables(selection):
    seen = []

    def observe(event):
        seen.append(
            (selection.version, selected(selection), selection.description)
        )

    _ = selection.individuals  # fill the cache
    selection.param.watch(observe, "description")
    selection.choose_sets([0])
    assert seen == [(1, [11], selection.description)]


def test_an_observer_of_the_version_sees_the_new_description(selection):
    seen = []
    selection.param.watch(
        lambda event: seen.append(selection.description.overrides),
        "version",
    )
    selection.override(10, False)
    assert seen == [{10: False}]


def test_the_observers_are_told_once_after_both_values_changed(selection):
    events = []
    selection.param.watch(
        lambda *seen: events.append(seen), ["description", "version"]
    )
    selection.override(10, False)
    assert len(events) == 1
    assert {event.name for event in events[0]} == {"description", "version"}


def test_the_tables_are_right_after_an_observer_fails(selection):
    def fail(event):
        raise RuntimeError("observer failed")

    _ = selection.individuals  # fill the cache
    watcher = selection.param.watch(fail, "version")
    with pytest.raises(RuntimeError, match="observer failed"):
        selection.choose_sets([0])
    selection.param.unwatch(watcher)
    assert selected(selection) == [11]
    selection.choose_sets([0])  # the same request again changes nothing
    assert selection.version == 1


# ---------------------------------------------------------------------------
# Going back to the default
# ---------------------------------------------------------------------------


def test_a_population_can_be_reset_when_its_set_has_no_individuals(selection):
    selection.reassign(-1, 0)
    assert -1 not in selection.populated_sample_sets()
    selection.reassign(-1, -1)  # -1 is nobody's set now
    assert selection.description.reassignments == {}
    assert ids(selection) == [1, 0, 1, -1, 2]


def test_an_individual_can_be_reset_when_its_set_has_no_individuals(
    selection,
):
    selection.assign(13, 0)
    assert -1 not in selection.populated_sample_sets()
    selection.assign(13, -1)
    assert selection.description.assignments == {}


def test_a_reset_does_not_clear_other_assignments(selection):
    selection.assign(13, 0)
    selection.assign(12, 0)
    selection.assign(13, -1)
    assert selection.description.assignments == {12: 0}


def test_other_unknown_targets_are_still_refused_after_a_move(selection):
    selection.reassign(-1, 0)
    with pytest.raises(ValueError, match="Unknown sample set"):
        selection.reassign(1, -1)
    with pytest.raises(ValueError, match="Unknown sample set"):
        selection.assign(10, -1)


def test_the_other_mutable_cells_of_individuals_are_copied_too(
    individuals, sample_sets
):
    individuals["parents"] = [[-1, -1] for _ in range(5)]
    individuals["location"] = [np.array([1.0, 2.0]) for _ in range(5)]
    selection = Selection(individuals, sample_sets, palette=PALETTE)
    individuals.at[10, "location"][0] = 99.0
    individuals.at[10, "parents"].append(7)
    returned = selection.individuals
    returned.at[11, "location"][0] = 98.0
    returned.at[11, "parents"].append(6)
    base = selection.base_individuals
    base.at[12, "location"][0] = 97.0
    other = Selection(individuals, sample_sets, palette=PALETTE)
    again = selection.individuals
    assert again.at[10, "location"].tolist() == [1.0, 2.0]
    assert again.at[11, "location"].tolist() == [1.0, 2.0]
    assert again.at[12, "location"].tolist() == [1.0, 2.0]
    assert again.at[10, "parents"] == [-1, -1]
    assert again.at[11, "parents"] == [-1, -1]
    assert other.individuals.at[11, "parents"] == [-1, -1]


def test_nested_mutable_cells_are_copied_recursively(individuals, sample_sets):
    individuals["metadata"] = [{"tags": ["a"], "more": {"x": [1]}}] * 5
    selection = Selection(individuals, sample_sets, palette=PALETTE)
    individuals.at[10, "metadata"]["tags"].append("input")
    returned = selection.individuals
    returned.at[11, "metadata"]["tags"].append("returned")
    returned.at[11, "metadata"]["more"]["x"].append(2)
    base = selection.base_individuals
    base.at[12, "metadata"]["tags"].append("base")
    again = selection.individuals
    for key in (10, 11, 12, 13, 14):
        assert again.at[key, "metadata"] == {
            "tags": ["a"],
            "more": {"x": [1]},
        }


def test_cells_that_are_immutable_are_shared(individuals, sample_sets):
    individuals["metadata"] = [b'{"name": "x"}'] * 5
    selection = Selection(individuals, sample_sets, palette=PALETTE)
    assert selection.individuals.at[10, "metadata"] == b'{"name": "x"}'


# ---------------------------------------------------------------------------
# An observer that fails
# ---------------------------------------------------------------------------


def test_a_failing_observer_leaves_the_change_made_and_says_so(selection):
    def fail(event):
        raise RuntimeError("observer failed")

    selection.param.watch(fail, "version")
    with pytest.raises(RuntimeError, match="observer failed") as error:
        selection.add_sample_set("D")
    assert any("change was made" in note for note in error.value.__notes__)
    assert selection.description.added_sets == {3: ("D", "#d")}
    assert selection.version == 1


def test_an_error_that_is_not_from_an_observer_has_no_such_note(selection):
    with pytest.raises(ValueError, match="already in use") as error:
        selection.add_sample_set("A")
    assert not getattr(error.value, "__notes__", [])


def test_copying_individuals_copies_the_lists_and_ignores_text_columns():
    table = pd.DataFrame(
        {"name": ["a", "b"], "nodes": [[0, 1], [2]], "population": [1, 2]}
    )
    with warnings.catch_warnings():
        # pandas 3 warns if the string columns are taken for object ones.
        warnings.simplefilter("error")
        copy = _copy_individuals(table)
    assert copy["nodes"][0] == table["nodes"][0]
    assert copy["nodes"][0] is not table["nodes"][0]
    pd.testing.assert_series_equal(copy["name"], table["name"])


def test_copying_individuals_works_with_duplicate_column_labels():
    table = pd.DataFrame(
        [[1, [0, 1], 2, "x"]],
        columns=["population", "nodes", "population", "a"],
    )
    copy = _copy_individuals(table)
    assert copy.iloc[0, 1] == table.iloc[0, 1]
    assert copy.iloc[0, 1] is not table.iloc[0, 1]
    assert list(copy.columns) == list(table.columns)


def test_a_selection_refuses_sample_sets_with_equal_names(
    individuals, sample_sets
):
    sample_sets["name"] = ["A", "A", "C"]
    with pytest.raises(ValueError, match="different names"):
        Selection(individuals, sample_sets, palette=PALETTE)
