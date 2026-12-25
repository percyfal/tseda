"""Tests for the edge computations."""

import warnings

import numpy as np
import pandas as pd
import pytest

from tseda.compute import (
    edge_coverage,
    edge_table,
    edge_time_breaks,
    edge_time_histogram,
)

# two_tree_ts has 12 edges. In each tree four edges (the samples to their
# cherries) have a parent at time 1 and a child at time 0, and two (the
# cherries to the root) have a parent at time 2 and a child at time 1.
# Trees: [0, 50) and [50, 100).


def test_an_edge_has_the_time_of_its_parent(two_tree_ts):
    table = edge_table(two_tree_ts)
    assert list(table.columns) == ["left", "right", "time"]
    assert len(table) == 12
    assert sorted(table["time"]) == [1] * 8 + [2] * 4
    first_tree = table[table["left"] == 0]
    assert (first_tree["right"] == 50).all()
    assert sorted(first_tree["time"]) == [1, 1, 1, 1, 2, 2]


def test_an_edge_can_have_the_time_of_its_child(two_tree_ts):
    table = edge_table(two_tree_ts, use_child_time=True)
    assert sorted(table["time"]) == [0] * 8 + [1] * 4


def test_edges_that_are_not_positive_can_be_left_out(two_tree_ts):
    table = edge_table(two_tree_ts, use_child_time=True, positive_only=True)
    assert len(table) == 4
    assert (table["time"] == 1).all()
    assert list(table.index) == [0, 1, 2, 3]
    parents = edge_table(two_tree_ts, positive_only=True)
    assert len(parents) == 12


def test_log_breaks_are_equally_wide_on_a_log_axis():
    breaks = edge_time_breaks(np.array([0.0, 2.0, 8.0, 32.0]), 4)
    assert breaks.tolist() == pytest.approx([2, 4, 8, 16, 32])


def test_linear_breaks_start_at_the_youngest_time():
    breaks = edge_time_breaks(np.array([0.0, 2.0, 8.0]), 4, log=False)
    assert breaks.tolist() == [0, 2, 4, 6, 8]


def test_one_time_gives_bins_that_still_have_a_width():
    assert edge_time_breaks(np.array([3.0, 3.0]), 1).tolist() == [3, 6]
    breaks = edge_time_breaks(np.array([3.0, 3.0]), 1, log=False)
    assert breaks.tolist() == [3, 4]


@pytest.mark.parametrize("log", [True, False])
def test_times_that_are_almost_equal_still_give_increasing_breaks(log):
    times = np.array([1.0, np.nextafter(1.0, 2.0)])
    breaks = edge_time_breaks(times, 100, log=log)
    assert len(breaks) == 101
    assert np.all(np.diff(breaks) > 0)
    assert breaks[0] <= times.min()
    assert breaks[-1] >= times.max()


def test_the_same_huge_time_still_gives_increasing_breaks():
    # One added to a time of 2**53 is the same number.
    times = np.array([2.0**53, 2.0**53])
    breaks = edge_time_breaks(times, 10, log=False)
    assert np.all(np.diff(breaks) > 0)
    assert breaks[0] == 2.0**53
    assert breaks[-1] >= 2.0**53


SMALLEST = float(np.nextafter(0.0, 1.0))
LARGEST = float(np.finfo(float).max)


@pytest.mark.parametrize("log", [True, False])
@pytest.mark.parametrize(
    "times",
    [
        [SMALLEST, SMALLEST],
        [SMALLEST, 2 * SMALLEST],
        [1e308, 1e308],
        [LARGEST, LARGEST],
        [LARGEST, float(np.nextafter(LARGEST, 0.0))],
    ],
    ids=["smallest", "smallest-pair", "1e308", "largest", "largest-pair"],
)
def test_breaks_at_the_limits_of_floating_point_are_usable(times, log):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no overflow on the way
        breaks = edge_time_breaks(np.array(times), 100, log=log)
    assert len(breaks) == 101
    assert np.all(np.isfinite(breaks))
    assert np.all(np.diff(breaks) > 0)
    assert breaks[0] <= min(times)
    assert breaks[-1] >= max(times)


@pytest.mark.parametrize(
    ("times", "num_bins", "log"),
    [
        ([1.0, 2.0], 0, True),
        ([], 2, True),
        ([0.0, 0.0], 2, True),
        ([], 2, False),
    ],
)
def test_time_breaks_that_cannot_be_chosen_are_refused(times, num_bins, log):
    with pytest.raises(ValueError, match="bin"):
        edge_time_breaks(np.array(times), num_bins, log=log)


def test_the_histogram_adds_up_the_span_of_the_edges(two_tree_ts):
    table = edge_table(two_tree_ts)
    histogram = edge_time_histogram(table, num_bins=2)
    # Eight edges of span 50 at time 1 and four at time 2, the oldest.
    assert histogram["span"].tolist() == [400, 200]
    assert histogram["start"].tolist() == pytest.approx([1, 2**0.5])
    assert histogram["end"].tolist() == pytest.approx([2**0.5, 2])


def test_the_histogram_of_child_times_leaves_out_the_samples(two_tree_ts):
    table = edge_table(two_tree_ts, use_child_time=True)
    log = edge_time_histogram(table, num_bins=2, log=True)
    assert log["span"].tolist() == [200, 0]
    linear = edge_time_histogram(table, num_bins=2, log=False)
    assert linear["span"].tolist() == [400, 200]


def test_the_histogram_without_edges_is_empty():
    nothing = pd.DataFrame({"left": [], "right": [], "time": []})
    histogram = edge_time_histogram(nothing)
    assert histogram.empty
    assert list(histogram.columns) == ["start", "end", "span"]
    samples = pd.DataFrame({"left": [0.0], "right": [1.0], "time": [0.0]})
    assert edge_time_histogram(samples, log=True).empty


def test_a_histogram_needs_a_bin():
    table = pd.DataFrame({"left": [0.0], "right": [1.0], "time": [1.0]})
    with pytest.raises(ValueError, match="bin"):
        edge_time_histogram(table, num_bins=0)


def test_coverage_counts_the_edges_in_each_window_and_time_bin(two_tree_ts):
    table = edge_table(two_tree_ts)
    counts = edge_coverage(table, [0, 50, 100], [1, 1.5, 2])
    # Time 1: four edges in each tree; time 2, the last break: two each.
    assert counts.to_numpy().tolist() == [[4, 4], [2, 2]]
    assert counts.index.tolist() == [1, 1.5]
    assert counts.columns.tolist() == [0, 50]


def test_an_edge_that_ends_on_a_break_does_not_reach_the_next_window(
    two_tree_ts,
):
    table = edge_table(two_tree_ts)
    counts = edge_coverage(table, [0, 25, 50, 100], [1, 1.5, 2])
    assert counts.to_numpy().tolist() == [[4, 4, 4], [2, 2, 2]]


def test_an_edge_is_counted_in_every_window_it_overlaps():
    table = pd.DataFrame(
        {"left": [10.0], "right": [60.0], "time": [1.0]},
    )
    counts = edge_coverage(table, [0, 20, 40, 60, 80], [1, 2])
    assert counts.to_numpy().tolist() == [[1, 1, 1, 0]]


def test_only_the_edges_in_the_time_bins_are_counted(two_tree_ts):
    table = edge_table(two_tree_ts)
    counts = edge_coverage(table, [0, 50, 100], [1.5, 3])
    assert counts.to_numpy().tolist() == [[2, 2]]
    young = edge_coverage(table, [0, 100], [0.5, 1.5])
    assert young.to_numpy().tolist() == [[8]]


def test_a_grid_that_is_narrower_than_the_genome_counts_what_it_covers(
    two_tree_ts,
):
    table = edge_table(two_tree_ts)
    counts = edge_coverage(table, [60, 100], [1, 3])
    assert counts.to_numpy().tolist() == [[6]]


def test_coverage_equals_counting_the_edges_one_by_one():
    rng = np.random.default_rng(7)
    num = 400
    left = rng.uniform(0, 90, num)
    table = pd.DataFrame(
        {
            "left": left,
            "right": left + rng.uniform(0.1, 30, num),
            "time": np.exp(rng.uniform(0, 5, num)),
        }
    )
    x_breaks = np.linspace(0, 120, 13)
    t_breaks = np.geomspace(1, np.exp(5), 8)
    counts = edge_coverage(table, x_breaks, t_breaks)
    expected = np.zeros((7, 12), dtype=int)
    for edge in table.itertuples():
        row = np.searchsorted(t_breaks, edge.time, side="right") - 1
        row = min(row, 6)
        for column in range(12):
            if (
                edge.left < x_breaks[column + 1]
                and edge.right > (x_breaks[column])
            ):
                expected[row, column] += 1
    assert counts.to_numpy().tolist() == expected.tolist()


def test_coverage_needs_two_breaks_on_each_axis(two_tree_ts):
    table = edge_table(two_tree_ts)
    with pytest.raises(ValueError, match="two breakpoints"):
        edge_coverage(table, [0], [1, 2])
    with pytest.raises(ValueError, match="two breakpoints"):
        edge_coverage(table, [0, 100], [1])


@pytest.mark.parametrize(
    ("x_breaks", "time_breaks"),
    [
        ([0, 100, 50], [1, 2]),
        ([0, 50, 50, 100], [1, 2]),
        ([0, 100], [0, 2, 1]),
        ([0, 100], [1, 1]),
        ([0, np.nan, 100], [1, 2]),
        ([0, 100], [1, np.nan]),
        ([0, 100], [np.nan, 2]),
    ],
)
def test_coverage_needs_increasing_breaks(two_tree_ts, x_breaks, time_breaks):
    table = edge_table(two_tree_ts)
    with pytest.raises(ValueError, match="increasing"):
        edge_coverage(table, x_breaks, time_breaks)
