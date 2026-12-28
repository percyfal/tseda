"""Tests for the clustering of the rows of a matrix."""

import math

import numpy as np
import pandas as pd
import pytest

from tseda.compute import Clustering, cluster_matrix
from tseda.compute.cluster import METHODS, SEGMENT_COLUMNS

# Two pairs far apart: a and b, c and d.
POINTS = pd.DataFrame(
    [[0.0, 0.0], [5.0, 5.0], [0.1, 0.0], [5.1, 5.0]],
    index=["a", "c", "b", "d"],
)


def names_in_order(data, result):
    return [data.index[i] for i in result.order]


def merges(result):
    """Return the height at which each merge joins, lowest first.

    A merge is three segments: two vertical ones that rise from the
    branches (from the height of the branch to the height of the merge) and
    a horizontal one at the height of the merge.
    """
    horizontal = result.segments[
        result.segments.height0 == result.segments.height1
    ]
    return sorted(horizontal.height0.tolist())


def test_the_rows_that_are_close_are_next_to_each_other():
    result = cluster_matrix(POINTS)
    names = names_in_order(POINTS, result)
    assert sorted(result.order) == [0, 1, 2, 3]
    assert {frozenset(names[:2]), frozenset(names[2:])} == {
        frozenset("ab"),
        frozenset("cd"),
    }


def test_the_branches_join_at_the_average_distances():
    result = cluster_matrix(POINTS)
    pairs = [
        math.dist([0.0, 0.0], [5.0, 5.0]),
        math.dist([0.0, 0.0], [5.1, 5.0]),
        math.dist([0.1, 0.0], [5.0, 5.0]),
        math.dist([0.1, 0.0], [5.1, 5.0]),
    ]
    assert merges(result) == pytest.approx([0.1, 0.1, np.mean(pairs)])


def test_the_single_method_joins_at_the_shortest_distance():
    result = cluster_matrix(POINTS, method="single")
    shortest = math.dist([0.1, 0.0], [5.0, 5.0])
    assert merges(result)[-1] == pytest.approx(shortest)


def test_the_complete_method_joins_at_the_longest_distance():
    result = cluster_matrix(POINTS, method="complete")
    longest = math.dist([0.0, 0.0], [5.1, 5.0])
    assert merges(result)[-1] == pytest.approx(longest)


def test_a_segment_has_a_position_for_each_leaf_in_its_category():
    result = cluster_matrix(POINTS)
    segments = result.segments
    assert list(segments.columns) == SEGMENT_COLUMNS
    assert len(segments) == 9  # three merges of three segments
    starts = segments.position0[segments.height0 == 0]
    ends = segments.position1[segments.height1 == 0]
    assert sorted(set(starts) | set(ends)) == [0.5, 1.5, 2.5, 3.5]
    positions = set(segments.position0) | set(segments.position1)
    assert min(positions) == 0.5
    assert max(positions) == 3.5


def test_the_top_branch_is_joined_over_the_middle_of_each_pair():
    result = cluster_matrix(POINTS)
    segments = result.segments
    top = segments[segments.height0 == max(merges(result))]
    # Leaves 0, 1 and 2, 3 are pairs, centred at 1.0 and 3.0.
    assert sorted([top.position0.iloc[0], top.position1.iloc[0]]) == [1.0, 3.0]


def test_the_matrix_is_not_changed():
    before = POINTS.copy()
    cluster_matrix(POINTS)
    pd.testing.assert_frame_equal(POINTS, before)


def test_the_result_is_the_same_each_time():
    first = cluster_matrix(POINTS)
    second = cluster_matrix(POINTS)
    assert first.order == second.order
    pd.testing.assert_frame_equal(first.segments, second.segments)


def test_a_value_that_is_not_finite_counts_as_zero():
    data = POINTS.copy()
    data[2] = [np.nan, np.nan, np.inf, -np.inf]
    result = cluster_matrix(data)
    assert merges(result)[:2] == pytest.approx([0.1, 0.1])


def test_one_row_and_no_rows_are_left_as_they_are():
    one = cluster_matrix(POINTS.iloc[:1])
    assert one.order == [0]
    assert one.segments.empty
    assert list(one.segments.columns) == SEGMENT_COLUMNS
    none = cluster_matrix(POINTS.iloc[:0])
    assert none.order == []


def test_two_rows_have_one_merge():
    result = cluster_matrix(POINTS.iloc[:2])
    assert sorted(result.order) == [0, 1]
    assert merges(result) == pytest.approx([math.dist([0, 0], [5, 5])])


DISTANCES = pd.DataFrame(
    [
        [0.0, 0.1, 0.9, 0.8],
        [0.1, 0.0, 0.7, 0.9],
        [0.9, 0.7, 0.0, 0.2],
        [0.8, 0.9, 0.2, 0.0],
    ],
    index=list("abcd"),
    columns=list("abcd"),
)


def test_distances_are_used_as_they_are():
    result = cluster_matrix(DISTANCES, precomputed=True)
    names = names_in_order(DISTANCES, result)
    assert {frozenset(names[:2]), frozenset(names[2:])} == {
        frozenset("ab"),
        frozenset("cd"),
    }
    # average of 0.9, 0.8, 0.7, 0.9
    assert merges(result) == pytest.approx([0.1, 0.2, 0.825])


def test_an_empty_diagonal_does_not_matter():
    values = DISTANCES.to_numpy(copy=True)
    np.fill_diagonal(values, np.nan)
    data = pd.DataFrame(
        values, index=DISTANCES.index, columns=DISTANCES.columns
    )
    result = cluster_matrix(data, precomputed=True)
    assert merges(result) == pytest.approx([0.1, 0.2, 0.825])


def test_a_missing_distance_is_the_largest_one():
    data = DISTANCES.copy()
    data.loc["a", "c"] = data.loc["c", "a"] = np.nan
    result = cluster_matrix(data, precomputed=True)
    # The largest distance, 0.9, takes its place (it was 0.9), so the top
    # merge is as before; taken as 0 it would be (0 + 0.8 + 0.7 + 0.9) / 4.
    assert merges(result) == pytest.approx([0.1, 0.2, 0.825])


def test_the_two_triangles_are_averaged():
    data = DISTANCES.copy()
    data.loc["a", "b"] = 0.5  # the other triangle has 0.1: mean 0.3
    result = cluster_matrix(data, precomputed=True)
    assert merges(result)[:2] == pytest.approx([0.2, 0.3])


def test_a_matrix_of_distances_must_be_square():
    with pytest.raises(ValueError, match="square"):
        cluster_matrix(DISTANCES.iloc[:, :3], precomputed=True)


def test_an_unknown_method_is_refused():
    with pytest.raises(ValueError, match="Unknown method"):
        cluster_matrix(POINTS, method="median-ish")


def test_ward_needs_euclidean_distances():
    with pytest.raises(ValueError, match="ward"):
        cluster_matrix(DISTANCES, method="ward", precomputed=True)
    assert merges(cluster_matrix(POINTS, method="ward"))


@pytest.mark.parametrize("method", [m for m in METHODS if m != "ward"])
def test_every_method_orders_all_rows_once(method):
    result = cluster_matrix(DISTANCES, method=method, precomputed=True)
    assert isinstance(result, Clustering)
    assert sorted(result.order) == [0, 1, 2, 3]


NEGATIVE = [[0.0, -0.2, -0.2], [-0.2, 0.0, -0.2], [-0.2, -0.2, 0.0]]


def test_negative_distances_are_taken_as_zero():
    data = pd.DataFrame(NEGATIVE, index=list("abc"), columns=list("abc"))
    result = cluster_matrix(data, precomputed=True)
    assert sorted(result.order) == [0, 1, 2]
    assert (result.segments[["height0", "height1"]] == 0).all().all()


def test_a_negative_distance_clusters_as_a_zero_one():
    negative = pd.DataFrame(
        [
            [0, -0.3, 0.8, 0.8],
            [-0.3, 0, 0.8, 0.8],
            [0.8, 0.8, 0, 0.1],
            [0.8, 0.8, 0.1, 0],
        ],
        index=list("abcd"),
        columns=list("abcd"),
    )
    clipped = negative.clip(lower=0)
    expected = cluster_matrix(clipped, precomputed=True)
    got = cluster_matrix(negative, precomputed=True)
    assert got.order == expected.order
    pd.testing.assert_frame_equal(got.segments, expected.segments)


def test_the_matrix_is_not_changed_by_the_clustering():
    data = pd.DataFrame(NEGATIVE)
    cluster_matrix(data, precomputed=True)
    assert data.to_numpy().min() == -0.2
