"""Tests for the tree balance indexes."""

import numpy as np
import pandas as pd
import pytest
import tskit

from tseda.compute import (
    BALANCE_STATS,
    balance_tables,
    defined_fractions,
    tree_balance,
    window_means,
    windowed_balance,
)


def two_trees():
    """Four samples; ((0,1),(2,3)) on [0, 5) and (((0,1),2),3) on [5, 10).

    By hand, the first tree has Sackin 8, B1 2, B2 log10(4) and Colless 0,
    and the second has Sackin 9, B1 1.5, B2 0.5268025 and Colless 3.
    """
    tables = tskit.TableCollection(10)
    for _ in range(4):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    for time in (1, 1, 3, 2, 3):
        tables.nodes.add_row(time=time)
    # 4 = (0, 1), 5 = (2, 3), 6 = (4, 5), 7 = (4, 2), 8 = (7, 3)
    for parent, child, left, right in [
        (4, 0, 0, 10),
        (4, 1, 0, 10),
        (5, 2, 0, 5),
        (5, 3, 0, 5),
        (6, 4, 0, 5),
        (6, 5, 0, 5),
        (7, 4, 5, 10),
        (7, 2, 5, 10),
        (8, 7, 5, 10),
        (8, 3, 5, 10),
    ]:
        tables.edges.add_row(left, right, parent, child)
    tables.sort()
    return tables.tree_sequence()


FIRST = {
    "sackin": 8,
    "b1": 2,
    "b2": np.log10(4),
    "colless": 0,
}
SECOND = {
    "sackin": 9,
    "b1": 1.5,
    "b2": -(0.5 * np.log10(0.5) + 0.25 * np.log10(0.25))
    - 0.25 * np.log10(0.125),
    "colless": 3,
}


def test_the_balance_of_each_tree_is_worked_out_by_hand():
    table = tree_balance(two_trees(), range(4))
    assert table[["left", "right"]].values.tolist() == [[0, 5], [5, 10]]
    for stat in BALANCE_STATS:
        assert table[stat].tolist() == pytest.approx(
            [FIRST[stat], SECOND[stat]]
        )


def test_the_columns_are_the_interval_and_the_four_indexes():
    table = tree_balance(two_trees(), range(4))
    assert list(table.columns) == ["left", "right", *BALANCE_STATS]


def test_a_balanced_and_a_comb_tree_have_the_known_values():
    balanced = tskit.Tree.generate_balanced(8).tree_sequence
    comb = tskit.Tree.generate_comb(8).tree_sequence
    one = tree_balance(balanced, range(8)).iloc[0]
    assert (one.sackin, one.b1, one.colless) == (24, 5, 0)
    assert one.b2 == pytest.approx(np.log10(8))
    other = tree_balance(comb, range(8)).iloc[0]
    assert (other.sackin, other.colless) == (35, 21)
    assert other.b1 == pytest.approx(2.45)


def test_the_tree_of_some_samples_is_not_the_tree_of_all():
    ts = two_trees()
    # Samples 0, 1 and 2: ((0,1),2) in both trees, so the same everywhere.
    table = tree_balance(ts, [0, 1, 2])
    assert table.sackin.tolist() == [5, 5]
    assert table.colless.tolist() == [1, 1]
    assert table.left.tolist() == [0, 5]


def test_trees_that_are_equal_for_the_samples_are_one_tree():
    ts = two_trees()
    table = tree_balance(ts, [0, 1])
    assert table[["left", "right"]].values.tolist() == [[0, 10]]
    assert table.sackin.tolist() == [2]


def test_a_polytomy_has_no_colless_but_has_the_others():
    ts = tskit.Tree.generate_star(5).tree_sequence
    row = tree_balance(ts, range(5)).iloc[0]
    assert np.isnan(row.colless)
    assert row.sackin == 5
    assert row.b1 == 0
    assert row.b2 == pytest.approx(np.log10(5))


def test_several_roots_leave_only_sackin_and_b1():
    # Cut above time 1.5: the roots are 4 and 5 in the first tree, and 4, 2
    # and 3 in the second, so Sackin is 4 (four leaves at depth 1) and 2.
    ts = two_trees().decapitate(1.5)
    table = tree_balance(ts, range(4))
    assert table.sackin.tolist() == [4, 2]
    assert table.b1.tolist() == [0, 0]
    assert table.b2.isna().all()
    assert table.colless.isna().all()


def test_one_sample_has_no_tree_to_measure():
    ts = two_trees()
    table = tree_balance(ts, [2])
    assert table[["left", "right"]].values.tolist() == [[0, 10]]
    assert table[list(BALANCE_STATS)].isna().all(axis=None)


@pytest.mark.parametrize(
    ("samples", "message"),
    [
        ([], "must not be empty"),
        ([0, 0, 1], "more than once"),
        ([0, 99], "between 0 and"),
        ([-1, 0], "between 0 and"),
    ],
)
def test_samples_that_cannot_be_used_are_refused(samples, message):
    with pytest.raises(ValueError, match=message):
        tree_balance(two_trees(), samples)


def test_the_tables_are_in_the_order_of_the_sets_and_may_overlap():
    tables = balance_tables(two_trees(), {"b": [0, 1, 2], "a": [1, 2, 3]})
    assert list(tables) == ["b", "a"]
    assert tables["b"].sackin.tolist() == [5, 5]


def test_no_set_or_an_empty_set_is_refused():
    with pytest.raises(ValueError, match="At least one"):
        balance_tables(two_trees(), {})
    with pytest.raises(ValueError, match="empty"):
        balance_tables(two_trees(), {"a": []})


# The mean over windows.


def means(stat, breakpoints, sets=None):
    sets = sets or {"all": range(4)}
    tables = balance_tables(two_trees(), sets)
    return window_means(tables, breakpoints, stat)


def test_a_window_over_both_trees_is_the_mean_weighted_by_length():
    assert means("sackin", [0, 10])["all"].tolist() == [8.5]


def test_windows_that_follow_the_trees_give_the_value_of_each():
    frame = means("colless", [0, 5, 10])
    assert frame["all"].tolist() == [0, 3]
    assert frame.index.tolist() == [0, 5]


def test_a_window_edge_inside_a_tree_weights_by_the_part_inside():
    # [2, 6): 3 of the first tree (8) and 1 of the second (9).
    frame = means("sackin", [0, 2, 6, 10])
    assert frame["all"].tolist() == pytest.approx([8, (3 * 8 + 1 * 9) / 4, 9])


def test_a_window_inside_one_tree_has_its_value():
    assert means("sackin", [0, 1, 2, 10])["all"].tolist()[:2] == [8, 8]


def test_breakpoints_that_do_not_cover_the_sequence_count_only_their_part():
    # [2, 6) holds 3 of the first tree (8) and 1 of the second (9).
    assert means("sackin", [2, 6])["all"].tolist() == pytest.approx(
        [(3 * 8 + 1 * 9) / 4]
    )
    assert means("sackin", [0, 5])["all"].tolist() == [8]
    assert means("sackin", [5, 10])["all"].tolist() == [9]


def test_breakpoints_outside_the_sequence_count_nothing_there():
    assert np.isnan(means("sackin", [-5, 0])["all"]).all()
    assert np.isnan(means("sackin", [10, 15])["all"]).all()
    assert means("sackin", [-5, 5])["all"].tolist() == [8]
    assert means("sackin", [5, 15])["all"].tolist() == [9]
    assert means("sackin", [-5, 5, 15])["all"].tolist() == [8, 9]


def test_trees_where_the_index_is_not_defined_are_left_out():
    ts = tskit.Tree.generate_star(4, span=10).tree_sequence
    tables = balance_tables(ts, {"a": range(4)})
    frame = window_means(tables, [0, 5, 10], "colless")
    assert frame["a"].isna().all()


def test_only_the_defined_part_of_a_window_counts():
    ts = two_trees()
    table = tree_balance(ts, range(4)).copy()
    table.loc[1, "colless"] = np.nan  # the second tree is undefined
    frame = window_means({"a": table}, [0, 10], "colless")
    assert frame["a"].tolist() == [0.0]


def test_the_columns_are_the_keys_of_the_tables():
    frame = means("sackin", [0, 10], {("x", 1): [0, 1, 2], None: [1, 2, 3]})
    assert frame.columns.tolist() == [("x", 1), None]


def test_each_set_has_its_own_values():
    frame = means("sackin", [0, 5, 10], {"all": range(4), "three": [0, 1, 2]})
    assert frame["all"].tolist() == [8, 9]
    assert frame["three"].tolist() == [5, 5]


def test_an_index_that_does_not_exist_is_refused():
    tables = balance_tables(two_trees(), {"a": range(4)})
    with pytest.raises(ValueError, match="Unsupported balance index"):
        window_means(tables, [0, 10], "gini")
    with pytest.raises(ValueError, match="Unsupported balance index"):
        defined_fractions(tables, "gini")
    with pytest.raises(ValueError, match="At least one table"):
        window_means({}, [0, 10])


# How much is defined.


def test_the_defined_fraction_is_by_length():
    table = tree_balance(two_trees(), range(4)).copy()
    table.loc[0, "b2"] = np.nan  # the first tree, half of the sequence
    fractions = defined_fractions({"a": table, "b": table}, "b2")
    assert fractions.tolist() == [0.5, 0.5]
    assert defined_fractions({"a": table}, "sackin").tolist() == [1.0]


def test_a_stat_that_is_nowhere_defined_has_fraction_zero():
    ts = tskit.Tree.generate_star(4).tree_sequence
    tables = balance_tables(ts, {"a": range(4)})
    assert defined_fractions(tables, "colless").tolist() == [0.0]


# Only the accessible part of the genome.


def accessible_means(stat, breakpoints, accessible):
    tables = balance_tables(two_trees(), {"all": range(4)})
    return window_means(tables, breakpoints, stat, accessible)["all"]


def test_a_tree_counts_only_for_its_accessible_part():
    # Sackin is 8 on [0, 5) and 9 on [5, 10); 1 and 2 of it are accessible.
    mean = accessible_means("sackin", [0, 10], [(4, 7)])
    assert mean.tolist() == pytest.approx([(1 * 8 + 2 * 9) / 3])


def test_a_window_without_accessible_sequence_is_nan():
    mean = accessible_means("sackin", [0, 5, 10], [(0, 5)])
    assert mean.tolist()[0] == 8
    assert np.isnan(mean.tolist()[1])


def test_a_tree_without_edges_in_the_mask_is_not_a_zero():
    # Sackin is never 0 here, so a window that holds only masked trees
    # must be missing, not an average with zeros.
    mean = accessible_means("sackin", [0, 2.5, 5, 10], [(5, 10)])
    assert np.isnan(mean.tolist()[:2]).all()
    assert mean.tolist()[2] == 9


def test_intervals_that_touch_or_overlap_count_once():
    mean = accessible_means("sackin", [0, 10], [(4, 6), (6, 7), (5, 8)])
    assert mean.tolist() == pytest.approx([(1 * 8 + 3 * 9) / 4])


def test_all_of_the_sequence_accessible_changes_nothing():
    tables = balance_tables(two_trees(), {"a": range(4), "b": [0, 1]})
    expected = window_means(tables, [0, 3, 10], "b1")
    pd.testing.assert_frame_equal(
        window_means(tables, [0, 3, 10], "b1", [(0, 10)]), expected
    )


def test_the_accessible_intervals_must_fit_the_sequence():
    tables = balance_tables(two_trees(), {"a": range(4)})
    with pytest.raises(ValueError, match="outside the sequence"):
        window_means(tables, [0, 10], "sackin", [(5, 11)])
    with pytest.raises(ValueError, match="no accessible interval"):
        window_means(tables, [0, 10], "sackin", [])


def test_the_defined_fraction_is_of_the_accessible_sequence():
    table = tree_balance(two_trees(), range(4)).copy()
    table.loc[0, "b2"] = np.nan  # the first tree, [0, 5)
    # 2 of the first tree and 5 of the second are accessible.
    fractions = defined_fractions({"a": table}, "b2", [(3, 10)])
    assert fractions.tolist() == pytest.approx([5 / 7])
    assert defined_fractions({"a": table}, "b2", [(0, 4)]).tolist() == [0.0]
    assert defined_fractions({"a": table}, "b2", [(6, 9)]).tolist() == [1.0]


# The two steps together.


def test_windowed_balance_is_the_tables_and_the_means():
    ts = two_trees()
    sets = {"a": range(4), "b": [0, 1, 2]}
    expected = window_means(balance_tables(ts, sets), [0, 5, 10], "b1")
    pd.testing.assert_frame_equal(
        windowed_balance(ts, sets, "b1", windows=[0, 5, 10]), expected
    )


def test_windows_can_be_a_number_or_none():
    ts = two_trees()
    assert windowed_balance(ts, {"a": range(4)}, windows=2).index.tolist() == [
        0,
        5,
    ]
    assert windowed_balance(ts, {"a": range(4)}).index.tolist() == [0]


def test_windows_that_do_not_fit_the_sequence_are_refused():
    with pytest.raises(ValueError, match="start at 0"):
        windowed_balance(two_trees(), {"a": range(4)}, windows=[1, 10])
    with pytest.raises(ValueError, match="Unsupported"):
        windowed_balance(two_trees(), {"a": range(4)}, stat="x")
