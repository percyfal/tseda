"""Tests for the checks that the plots share."""

import pytest

from tseda.plots._checks import check_unique_names, check_unique_pair_labels


def test_distinct_names_pass():
    check_unique_names(["a", "b"], ["x", "y"])
    check_unique_pair_labels(["a", "b", "c"], ["x", "y", "z"])


def test_two_sets_with_one_name_are_refused():
    with pytest.raises(ValueError, match="have the same name 'x'"):
        check_unique_names(["a", "b"], ["x", "x"])


def test_a_set_named_like_a_pair_is_refused():
    with pytest.raises(ValueError, match="'A & B' stands for both"):
        check_unique_pair_labels([0, 1, 2], ["A", "B", "A & B"])


def test_two_pairs_with_one_label_are_refused():
    with pytest.raises(ValueError, match="'a & b & c' stands for both"):
        check_unique_pair_labels([0, 1, 2, 3], ["a & b", "c", "a", "b & c"])


def test_the_message_names_what_the_label_stands_for():
    with pytest.raises(
        ValueError, match=r"sample set 2 and the pair of sample sets 0 and 1"
    ):
        check_unique_pair_labels([0, 1, 2], ["A", "B", "A & B"])


def test_an_ampersand_alone_is_fine():
    check_unique_pair_labels([0, 1], ["A & B", "C"])
