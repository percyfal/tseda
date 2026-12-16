"""The windowed GNN agrees with the slow reference implementation."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import tskit
from _reference_gnn import (
    windowed_genealogical_nearest_neighbours as reference,
)

from tseda.compute import window_breakpoints
from tseda.gnn import PROGRESS_STEPS
from tseda.gnn import windowed_genealogical_nearest_neighbours as fast


def split_samples(ts, num_sets=2):
    """Divide the samples in `num_sets` sets by taking every k-th one."""
    samples = ts.samples()
    return {k: samples[k::num_sets].tolist() for k in range(num_sets)}


def assert_same(ts, focal, sample_sets, **kwargs):
    """Compare the two implementations, NaN included.

    A number of windows is turned into breakpoints first, as `gnn_haplotypes`
    does before calling the function.
    """
    if isinstance(kwargs.get("windows"), int):
        kwargs["windows"] = window_breakpoints(ts, kwargs["windows"])
    expected = reference(ts, focal, sample_sets, **kwargs)
    result = fast(ts, focal, sample_sets, **kwargs)
    assert result.shape == expected.shape
    np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
    np.testing.assert_allclose(result, expected, rtol=1e-12, equal_nan=True)


@pytest.fixture(scope="module")
def data_ts():
    return tskit.load("tests/data/test.trees")


@pytest.fixture(scope="module")
def arg_ts():
    """A simulated sequence with many trees and unary nodes."""
    msprime = pytest.importorskip("msprime")
    return msprime.sim_ancestry(
        samples=10,
        sequence_length=2e5,
        recombination_rate=1e-8,
        population_size=1e4,
        record_full_arg=True,
        random_seed=7,
    )


@pytest.mark.parametrize("windows", [None, 1, 7, 50, 500])
def test_windows_of_the_data(data_ts, windows):
    sample_sets = split_samples(data_ts, 3)
    focal = [*data_ts.individual(0).nodes, 5, 20]
    assert_same(data_ts, focal, sample_sets, windows=windows)


def test_windows_that_do_not_follow_the_trees(data_ts):
    length = data_ts.sequence_length
    windows = np.array([0, 0.1234 * length, 0.5 * length + 0.5, length])
    focal = [0, 1, 2]
    assert_same(data_ts, focal, split_samples(data_ts), windows=windows)


def test_windows_with_a_gap(data_ts):
    length = data_ts.sequence_length
    windows = np.array([0, 0.3 * length, 0.31 * length, length])
    assert_same(data_ts, [0, 1], split_samples(data_ts), windows=windows)


def test_a_balanced_tree():
    ts = tskit.Tree.generate_balanced(8).tree_sequence
    sets = {"a": [0, 1, 2], "b": [3, 4], "c": [5, 6, 7]}
    assert_same(ts, [0, 3, 6], sets, windows=1)
    assert_same(ts, [0, 3, 6], sets)


def test_a_tree_sequence_with_unary_nodes(arg_ts):
    assert arg_ts.num_trees > 50
    sets = split_samples(arg_ts, 2)
    assert_same(arg_ts, [0, 1, 2, 3], sets, windows=13)


def balanced_ts_with_isolated_sample():
    """Balanced tree of 4 leaves (internal nodes 4, 5) and isolated node 7."""
    tables = tskit.Tree.generate_balanced(4).tree_sequence.dump_tables()
    tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    return tables.tree_sequence()


def test_internal_and_isolated_focal_nodes():
    ts = balanced_ts_with_isolated_sample()
    sets = {"a": [0, 1], "b": [2, 3, 7]}
    focal = [0, 4, 7]  # a sample, an internal node, an isolated sample
    assert_same(ts, focal, sets, windows=2)
    result = fast(ts, focal, sets)
    assert np.isnan(result[2]).all()
    assert not np.isnan(result[1]).any()


def test_nodes_out_of_the_reference_sets(arg_ts):
    # Focal samples that are in none of the sets.
    samples = arg_ts.samples()
    sets = {0: samples[2:10].tolist(), 1: samples[10:].tolist()}
    assert_same(arg_ts, [0, 1], sets, windows=5)


def test_a_sequence_with_a_gap_in_the_trees(arg_ts):
    length = arg_ts.sequence_length
    gapped = arg_ts.delete_intervals([[0.4 * length, 0.6 * length]])
    sets = split_samples(gapped, 2)
    assert_same(gapped, [0, 1, 2], sets, windows=11)


def test_a_repeated_focal_node(data_ts):
    assert_same(data_ts, [3, 3, 4], split_samples(data_ts), windows=4)


@pytest.mark.parametrize(
    ("span_normalise", "time_normalise"),
    [(True, True), (True, False), (False, True)],
)
def test_time_windows_and_normalisation(
    arg_ts, span_normalise, time_normalise
):
    sets = split_samples(arg_ts, 2)
    top = arg_ts.max_root_time
    time_windows = np.array([-1.0, 0.1 * top, 0.5 * top, top])
    for windows in (None, 6):
        assert_same(
            arg_ts,
            [0, 1, 4],
            sets,
            windows=windows,
            time_windows=time_windows,
            span_normalise=span_normalise,
            time_normalise=time_normalise,
        )


def test_time_windows_without_windows(arg_ts):
    sets = split_samples(arg_ts, 2)
    time_windows = np.array([-1.0, 100.0, arg_ts.max_root_time])
    assert_same(arg_ts, [0, 5], sets, time_windows=time_windows)


def test_a_sample_in_two_sets_is_an_error(data_ts):
    with pytest.raises(ValueError, match="Duplicate"):
        fast(data_ts, [0], {0: [0, 1], 1: [1, 2]})


def test_progress_is_reported_in_steps_up_to_one(arg_ts):
    sets = split_samples(arg_ts, 2)
    reported = []
    windows = window_breakpoints(arg_ts, 20)
    result = fast(
        arg_ts, [0, 1], sets, windows=windows, progress=reported.append
    )
    assert len(reported) == PROGRESS_STEPS
    assert reported == sorted(reported)
    assert reported[0] > 0
    assert reported[-1] == 1.0
    expected = fast(arg_ts, [0, 1], sets, windows=windows)
    np.testing.assert_array_equal(result, expected)


def test_progress_works_for_one_tree():
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    reported = []
    sets = {"a": [0, 1], "b": [2, 3]}
    result = fast(ts, [0], sets, progress=reported.append)
    assert reported[-1] == 1.0
    np.testing.assert_array_equal(result, reference(ts, [0], sets))


def test_the_sweep_can_run_in_several_threads_at_once(arg_ts):
    # The compiled loop does not hold the GIL, so a server can run it in a
    # worker thread; the results must not depend on what else is running.
    sets = split_samples(arg_ts, 2)
    windows = window_breakpoints(arg_ts, 15)
    expected = fast(arg_ts, [0, 1], sets, windows=windows)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(fast, arg_ts, [0, 1], sets, windows=windows)
            for _ in range(8)
        ]
        for future in futures:
            np.testing.assert_array_equal(future.result(), expected)


@pytest.mark.parametrize("windows", [[0, 0.5], [0.5, 1], [0, 0.5, 0.5, 1]])
def test_windows_must_span_the_sequence(windows):
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    sets = {"a": [0, 1], "b": [2, 3]}
    with pytest.raises(ValueError, match="start at 0"):
        fast(ts, [0], sets, windows=windows)


@pytest.mark.parametrize("focal", [[7], [-1], [0, 100], [0.0], [[0]]])
def test_focal_nodes_must_be_nodes_of_the_tree_sequence(focal):
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    assert ts.num_nodes == 7
    sets = {"a": [0, 1], "b": [2, 3]}
    with pytest.raises(ValueError, match=r"[Ff]ocal"):
        fast(ts, focal, sets)


def test_focal_nodes_may_be_empty_or_a_numpy_array():
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    sets = {"a": [0, 1], "b": [2, 3]}
    assert fast(ts, [], sets).shape == (0, 2)
    np.testing.assert_array_equal(
        fast(ts, np.array([0, 2], dtype=np.int32), sets),
        fast(ts, [0, 2], sets),
    )


def test_half_precision_breakpoints_are_accepted():
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    sets = {"a": [0, 1], "b": [2, 3]}
    windows = [0, 0.5, 1]
    time_windows = [-1, 2]
    expected = fast(ts, [0], sets, windows=windows, time_windows=time_windows)
    result = fast(
        ts,
        [0],
        sets,
        windows=np.array(windows, dtype=np.float16),
        time_windows=np.array(time_windows, dtype=np.float16),
    )
    np.testing.assert_array_equal(result, expected)


def test_progress_callback_cannot_change_the_time_windows():
    # Two trees with a gap between them: the second is swept after the first
    # callback, which moves a breakpoint of the caller's array.
    tree = tskit.Tree.generate_balanced(4, span=10).tree_sequence
    ts = tree.delete_intervals([[4, 6]], simplify=False)
    sets = {"a": [0, 1], "b": [2, 3]}
    time_windows = np.array([-1.0, 0.5, 2.0])
    expected = fast(ts, [0], sets, time_windows=time_windows.copy())

    def change_breakpoint(_):
        time_windows[1] = 1.5

    result = fast(
        ts, [0], sets, time_windows=time_windows, progress=change_breakpoint
    )
    np.testing.assert_array_equal(result, expected)
