"""Tests for the sample set edits of a selection description."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from tseda.selection import (
    SelectionDescription,
    check_sample_set_name,
    check_unique_sample_set_names,
    edit_problems,
    next_sample_set_id,
    remove_sample_set,
    resolve,
    resolve_sample_sets,
    unused_color,
)


@pytest.fixture
def base():
    return pd.DataFrame(
        {
            "name": ["A", "B", "C"],
            "color": ["#a", "#b", "#c"],
            "predefined": [True, True, True],
        },
        index=pd.Index([0, 1, 2], name="sample_set_id"),
    )


def test_without_edits_the_base_is_returned_as_a_copy(base):
    resolved = resolve_sample_sets(SelectionDescription(), base)
    pd.testing.assert_frame_equal(resolved, base)
    assert resolved is not base
    resolved.loc[0, "name"] = "changed"
    assert base.loc[0, "name"] == "A"


def test_added_sets_follow_the_base_in_order_of_id(base):
    description = SelectionDescription(
        added_sets={7: ("late", "#7"), 3: ("early", "#3")}
    )
    resolved = resolve_sample_sets(description, base)
    assert resolved.index.tolist() == [0, 1, 2, 3, 7]
    assert resolved.name.tolist() == ["A", "B", "C", "early", "late"]
    assert resolved.color.tolist() == ["#a", "#b", "#c", "#3", "#7"]
    assert resolved.index.name == "sample_set_id"


def test_predefined_is_true_for_the_base_and_false_for_added_sets(base):
    description = SelectionDescription(added_sets={3: ("new", "#3")})
    resolved = resolve_sample_sets(description, base)
    assert resolved.predefined.tolist() == [True, True, True, False]
    assert resolved.predefined.dtype == bool


def test_renaming_and_recolouring_base_and_added_sets(base):
    description = SelectionDescription(
        added_sets={3: ("new", "#3")},
        renamed={1: "Bee", 3: "newer"},
        recolored={0: "#aa", 3: "#33"},
    )
    resolved = resolve_sample_sets(description, base)
    assert resolved.name.tolist() == ["A", "Bee", "C", "newer"]
    assert resolved.color.tolist() == ["#aa", "#b", "#c", "#33"]


def test_edits_of_sets_that_do_not_exist_are_ignored(base):
    description = SelectionDescription(renamed={9: "x"}, recolored={9: "#9"})
    resolved = resolve_sample_sets(description, base)
    pd.testing.assert_frame_equal(resolved, base)


def test_an_added_set_with_the_id_of_the_data_is_ignored(base):
    description = SelectionDescription(added_sets={1: ("clash", "#1")})
    resolved = resolve_sample_sets(description, base)
    assert resolved.name.tolist() == ["A", "B", "C"]


def test_predefined_is_derived_so_a_false_flag_in_the_base_is_set(base):
    base["predefined"] = [True, False, False]
    before = base.copy(deep=True)
    resolved = resolve_sample_sets(
        SelectionDescription(added_sets={3: ("new", "#3")}), base
    )
    assert resolved.predefined.tolist() == [True, True, True, False]
    pd.testing.assert_frame_equal(base, before)


def test_the_base_is_not_changed(base):
    before = base.copy(deep=True)
    description = SelectionDescription(
        added_sets={3: ("new", "#3")}, renamed={0: "x"}, recolored={1: "#x"}
    )
    resolve_sample_sets(description, base)
    pd.testing.assert_frame_equal(base, before)


def test_extra_columns_of_the_base_are_left_out(base):
    base["extra"] = 1
    resolved = resolve_sample_sets(SelectionDescription(), base)
    assert list(resolved.columns) == ["name", "color", "predefined"]


def test_an_empty_base_can_get_added_sets():
    base = pd.DataFrame(
        {"name": [], "color": [], "predefined": []},
        index=pd.Index([], dtype=int, name="sample_set_id"),
    )
    description = SelectionDescription(added_sets={0: ("only", "#0")})
    assert resolve_sample_sets(description, base).name.tolist() == ["only"]


def test_the_description_copies_and_converts_the_sample_set_edits():
    added = {np.int64(3): ("new", "#3")}
    renamed = {np.int32(1): "Bee"}
    description = SelectionDescription(
        added_sets=added, renamed=renamed, recolored={2: "#2"}
    )
    added[4] = ("later", "#4")
    renamed[2] = "later"
    assert description.added_sets == {3: ("new", "#3")}
    assert all(type(key) is int for key in description.added_sets)
    assert description.renamed == {1: "Bee"}
    assert description.recolored == {2: "#2"}


def test_the_default_description_has_no_sample_set_edits():
    description = SelectionDescription()
    assert description.added_sets == {}
    assert description.renamed == {}
    assert description.recolored == {}


# ---------------------------------------------------------------------------
# next_sample_set_id, unused_color, check_sample_set_name
# ---------------------------------------------------------------------------


def test_the_next_id_is_one_more_than_the_largest(base):
    assert next_sample_set_id(base, SelectionDescription()) == 3
    description = SelectionDescription(added_sets={8: ("x", "#8")})
    assert next_sample_set_id(base, description) == 9


def test_the_next_id_of_nothing_is_zero(base):
    assert next_sample_set_id(base.iloc[:0], SelectionDescription()) == 0


def test_a_removed_last_id_is_given_out_again(base):
    description = SelectionDescription(added_sets={3: ("x", "#3")})
    removed = remove_sample_set(description, 3, base)
    assert next_sample_set_id(base, removed) == 3


def test_the_first_unused_colour_is_chosen():
    assert unused_color(["#a"], ["#a", "#b", "#c"]) == "#b"
    assert unused_color([], ["#a", "#b"]) == "#a"
    assert unused_color(["#c", "#a"], ["#a", "#b", "#c"]) == "#b"


def test_when_all_colours_are_used_the_palette_is_cycled():
    palette = ["#a", "#b", "#c"]
    assert unused_color(["#a", "#b", "#c"], palette) == "#a"
    assert unused_color(["#a", "#b", "#c", "#a"], palette) == "#b"


def test_an_empty_palette_is_an_error():
    with pytest.raises(ValueError, match="no colours"):
        unused_color([], [])


def test_a_name_is_stripped_and_checked(base):
    assert check_sample_set_name("  new  ", base) == "new"


@pytest.mark.parametrize("name", ["", "   ", "\t"])
def test_a_blank_name_is_refused(base, name):
    with pytest.raises(ValueError, match="empty"):
        check_sample_set_name(name, base)


def test_a_name_in_use_is_refused_also_with_spaces_around_it(base):
    with pytest.raises(ValueError, match="already in use"):
        check_sample_set_name("B", base)
    with pytest.raises(ValueError, match="already in use"):
        check_sample_set_name(" B ", base)


def test_a_set_may_keep_its_own_name_but_not_take_that_of_another(base):
    assert check_sample_set_name("B", base, ignoring=1) == "B"
    with pytest.raises(ValueError, match="already in use"):
        check_sample_set_name("A", base, ignoring=1)


def test_ignoring_an_id_that_does_not_exist_is_allowed(base):
    assert check_sample_set_name("new", base, ignoring=99) == "new"


def test_names_are_compared_exactly(base):
    assert check_sample_set_name("a", base) == "a"


# ---------------------------------------------------------------------------
# remove_sample_set
# ---------------------------------------------------------------------------


@pytest.fixture
def full_description():
    return SelectionDescription(
        excluded_sets=[3, 1],
        reassignments={2: 3, 1: 0},
        assignments={10: 3, 11: 0},
        overrides={10: False},
        added_sets={3: ("new", "#3"), 4: ("other", "#4")},
        renamed={3: "newer", 4: "again"},
        recolored={3: "#33"},
    )


def test_removing_a_set_removes_every_mention_of_it(full_description, base):
    removed = remove_sample_set(full_description, 3, base)
    assert removed.excluded_sets == frozenset([1])
    assert removed.reassignments == {1: 0}
    assert removed.assignments == {11: 0}
    assert removed.added_sets == {4: ("other", "#4")}
    assert removed.renamed == {4: "again"}
    assert removed.recolored == {}
    assert removed.overrides == {10: False}


def test_removing_does_not_change_the_description(full_description, base):
    before = dataclasses.replace(full_description)
    remove_sample_set(full_description, 3, base)
    assert full_description == before


def test_removing_a_set_of_the_data_is_refused(full_description, base):
    with pytest.raises(ValueError, match="cannot be removed"):
        remove_sample_set(full_description, 1, base)


def test_removing_an_added_set_with_the_id_of_the_data_is_refused(base):
    # A saved description whose added set now clashes with the data: the id
    # is the data's, so removing it would scrub the choices made for it.
    description = SelectionDescription(
        added_sets={1: ("old", "#1")},
        excluded_sets=[1],
        assignments={10: 1},
        renamed={1: "Bee"},
    )
    with pytest.raises(ValueError, match="cannot be removed"):
        remove_sample_set(description, 1, base)
    assert description.excluded_sets == frozenset([1])
    assert description.assignments == {10: 1}


def test_removing_an_unknown_set_is_refused(full_description, base):
    with pytest.raises(ValueError, match="cannot be removed"):
        remove_sample_set(full_description, 99, base)


def test_the_individuals_of_a_removed_set_go_back_to_their_population(base):
    individuals = pd.DataFrame(
        {"population": [0, 1, 1, 2]}, index=pd.Index([10, 11, 12, 13])
    )
    description = SelectionDescription(
        added_sets={3: ("new", "#3")},
        reassignments={2: 3},
        assignments={10: 3, 12: 3},
    )
    moved = resolve(description, individuals)
    assert moved.sample_set_id.tolist() == [3, 1, 3, 3]
    back = resolve(remove_sample_set(description, 3, base), individuals)
    assert back.sample_set_id.tolist() == [0, 1, 1, 2]


def test_individuals_go_back_to_the_reassignment_of_their_population(base):
    individuals = pd.DataFrame(
        {"population": [0, 1]}, index=pd.Index([10, 11])
    )
    description = SelectionDescription(
        added_sets={3: ("new", "#3")},
        reassignments={1: 0},
        assignments={11: 3},
    )
    back = resolve(remove_sample_set(description, 3, base), individuals)
    assert back.sample_set_id.tolist() == [0, 0]


def test_a_set_that_reuses_the_id_does_not_inherit_the_old_exclusion(base):
    description = SelectionDescription(
        added_sets={3: ("new", "#3")}, excluded_sets=[3]
    )
    removed = remove_sample_set(description, 3, base)
    again = dataclasses.replace(removed, added_sets={3: ("again", "#3")})
    individuals = pd.DataFrame({"population": [0]}, index=pd.Index([10]))
    again = dataclasses.replace(again, assignments={10: 3})
    assert resolve(again, individuals).selected.tolist() == [True]


# ---------------------------------------------------------------------------
# edit_problems
# ---------------------------------------------------------------------------


def test_a_description_that_fits_has_no_edit_problems(base):
    description = SelectionDescription(
        added_sets={3: ("new", "#3")}, renamed={0: "x", 3: "y"}
    )
    assert edit_problems(description, base) == []


def test_edits_that_do_not_fit_the_data_are_reported(base):
    description = SelectionDescription(
        added_sets={2: ("clash", "#2")},
        renamed={9: "x"},
        recolored={8: "#8", 2: "#22"},
    )
    assert edit_problems(description, base) == [
        "Added sample set 2 has the id of a sample set of the data and is "
        "ignored.",
        "Rename of unknown sample set 9 is ignored.",
        "Recolour of unknown sample set 8 is ignored.",
    ]


def test_different_names_pass_the_uniqueness_check(base):
    check_unique_sample_set_names(base)


def test_equal_names_are_refused_and_the_sets_are_named(base):
    base["name"] = ["A", "A", "A"]
    base.loc[2, "name"] = "C"
    with pytest.raises(
        ValueError, match=r"'A' is the name of the sample sets 0, 1"
    ):
        check_unique_sample_set_names(base)


def test_every_repeated_name_is_reported(base):
    base["name"] = ["A", "B", "A"]
    base = pd.concat([base, base.rename(index={0: 3, 1: 4, 2: 5})])
    with pytest.raises(ValueError, match=r"'A'.*'B'"):
        check_unique_sample_set_names(base)
