"""Genealogical nearest neighbours (GNN) along haplotypes, in genomic windows.

`tskit` computes GNN for a whole tree sequence in C, but it has no windows.
This module sweeps over the trees once, keeps the number of samples of each
reference set below every node, and adds the result of each tree to the
windows it overlaps. The sweep is compiled with numba.

Based on the pure Python code from tskit.tests.test_stats, which is kept in
the tests (`tests/_reference_gnn.py`) to check this module against:

https://github.com/tskit-dev/tskit/pull/683/files#diff-e5e589330499b325320b2e3c205eaf350660b50691d3e1655f8789683e49dca6R399
"""

from collections.abc import Callable

import numpy as np
import tskit

from . import jit

# The sweep is done in this many pieces when a progress callback is given.
PROGRESS_STEPS = 100


def parse_time_windows(ts, time_windows):
    if time_windows is None:
        # Cover all node times, including zero and negative ones: nodes are
        # binned with `searchsorted`, which puts a time equal to the first
        # breakpoint outside the first window.
        earliest = np.nextafter(min(0.0, ts.nodes_time.min()), -np.inf)
        time_windows = [earliest, ts.max_root_time]
    # A copy, so that a progress callback cannot change the windows mid-sweep.
    return np.array(time_windows, dtype=np.float64)


def check_windows(ts, windows):
    """Return float64 window breakpoints, which must cover the sequence."""
    breakpoints = np.asarray(ts.parse_windows(windows), dtype=np.float64)
    if (
        len(breakpoints) < 2
        or not np.all(np.isfinite(breakpoints))
        or breakpoints[0] != 0
        or breakpoints[-1] != ts.sequence_length
        or np.any(breakpoints[1:] <= breakpoints[:-1])
    ):
        raise ValueError(
            "Windows must be finite, increasing, start at 0 and end at "
            f"the sequence length ({ts.sequence_length})"
        )
    return breakpoints


def check_focal(ts, focal):
    """Return a private copy of the focal node ids, checked to be nodes.

    The compiled sweep does not check array bounds, so an id outside the
    tree sequence would read other memory.
    """
    focal = np.array(focal)
    if focal.size == 0:
        return focal.astype(np.int64)
    if focal.ndim != 1 or focal.dtype.kind not in "iu":
        raise ValueError("Focal nodes must be a list of integer node ids")
    if focal.min() < 0 or focal.max() >= ts.num_nodes:
        raise ValueError(
            f"Focal node ids must be in 0..{ts.num_nodes - 1}, the nodes "
            "of the tree sequence"
        )
    return focal.astype(np.int64)


@jit.numba_jit(nogil=True)
def _sweep_trees(
    edges_left,
    edges_right,
    edges_parent,
    edges_child,
    insertion_order,
    removal_order,
    sequence_length,
    time,
    focal,
    reference_set_map,
    windows,
    time_windows,
    parent,
    sample_count,
    cursor,
    left_position,
    stop,
    sums,
    norm,
):
    """Add the trees from the current position up to `stop` to the windows.

    The trees are swept as `tskit` does: at each position the edges that end
    there are removed and the edges that start there are inserted, which
    keeps `parent` and `sample_count` (the number of samples of each
    reference set at or below a node) those of the current tree. The arrays
    that are results or state are changed in place, so that the sweep can be
    resumed where it stopped.

    Args:
        edges_left: Left coordinate of each edge.
        edges_right: Right coordinate of each edge.
        edges_parent: Parent node of each edge.
        edges_child: Child node of each edge.
        insertion_order: Edge ids in the order they are inserted.
        removal_order: Edge ids in the order they are removed.
        sequence_length: Length of the sequence.
        time: Time of each node.
        focal: Focal node ids, shape (number of focal nodes,).
        reference_set_map: Reference set of each node, or -1.
        windows: Window breakpoints, from 0 to `sequence_length`.
        time_windows: Time window breakpoints.
        parent: Parent of each node in the current tree, or -1.
        sample_count: Samples of each reference set below each node, shape
            (nodes, reference sets).
        cursor: State of the sweep, int64 array of the number of edges
            inserted, of edges removed and the index of the current window.
        left_position: One float, the left coordinate of the next tree.
        stop: Stop at the first tree boundary at or after this coordinate.
        sums: Sum of the neighbours, weighted by span, shape (windows, time
            windows, focal nodes, reference sets).
        norm: Sum of the spans, shape (windows, time windows, focal nodes).
    """
    num_edges = edges_left.shape[0]
    num_windows = windows.shape[0] - 1
    num_time_windows = time_windows.shape[0] - 1
    num_focal = focal.shape[0]
    num_sets = sample_count.shape[1]
    # Where the nearest neighbours of each focal node are, in this tree.
    neighbour_node = np.empty(num_focal, dtype=np.int64)
    neighbour_count = np.empty(num_focal, dtype=np.int64)
    neighbour_time_index = np.empty(num_focal, dtype=np.int64)

    j = cursor[0]
    k = cursor[1]
    window_index = cursor[2]
    left = left_position[0]
    while (j < num_edges or left < sequence_length) and left < stop:
        while k < num_edges and edges_right[removal_order[k]] == left:
            edge = removal_order[k]
            child = edges_child[edge]
            parent[child] = -1
            v = edges_parent[edge]
            while v != -1:
                for s in range(num_sets):
                    sample_count[v, s] -= sample_count[child, s]
                v = parent[v]
            k += 1
        while j < num_edges and edges_left[insertion_order[j]] == left:
            edge = insertion_order[j]
            child = edges_child[edge]
            parent[child] = edges_parent[edge]
            v = edges_parent[edge]
            while v != -1:
                for s in range(num_sets):
                    sample_count[v, s] += sample_count[child, s]
                v = parent[v]
            j += 1
        right = sequence_length
        if j < num_edges:
            right = min(right, edges_left[insertion_order[j]])
        if k < num_edges:
            right = min(right, edges_right[removal_order[k]])

        # The nearest neighbours do not change within a tree: find them once
        # for each focal node, and add them to every window of the tree.
        for f in range(num_focal):
            u = focal[f]
            delta = 1 if reference_set_map[u] != -1 else 0
            p = u
            total = 0
            while p != -1:
                total = 0
                for s in range(num_sets):
                    total += sample_count[p, s]
                if total > delta:
                    break
                p = parent[p]
            neighbour_node[f] = p
            neighbour_count[f] = total - delta
            neighbour_time_index[f] = -1
            if p != -1:
                time_index = np.searchsorted(time_windows, time[p]) - 1
                if 0 <= time_index < num_time_windows:
                    neighbour_time_index[f] = time_index

        while windows[window_index] < right and window_index < num_windows:
            w_left = windows[window_index]
            w_right = windows[window_index + 1]
            span = min(right, w_right) - max(left, w_left)
            for f in range(num_focal):
                time_index = neighbour_time_index[f]
                if time_index == -1:
                    continue
                p = neighbour_node[f]
                scale = span / neighbour_count[f]
                own_set = reference_set_map[focal[f]]
                for s in range(num_sets):
                    n = sample_count[p, s]
                    if own_set == s:
                        n -= 1
                    sums[window_index, time_index, f, s] += n * scale
                norm[window_index, time_index, f] += span
            if w_right <= right:
                window_index += 1
            else:
                # The window goes on in the next tree.
                break
        left = right

    cursor[0] = j
    cursor[1] = k
    cursor[2] = window_index
    left_position[0] = left


def windowed_genealogical_nearest_neighbours(
    ts: tskit.TreeSequence,
    focal,
    sample_sets,
    windows=None,
    time_windows=None,
    span_normalise: bool = True,
    time_normalise: bool = True,
    progress: Callable[[float], None] | None = None,
) -> np.ndarray:
    """Compute the GNN of focal nodes in genomic and time windows.

    For each focal node and tree, the nearest neighbours are the reference
    samples below the first ancestor that has any (other than the focal node
    itself). The result is the proportion of them in each sample set,
    averaged over the trees of a window, weighted by span, and binned by the
    time of that ancestor.

    Args:
        ts: Tree sequence to analyse.
        focal: Focal node ids.
        sample_sets: Mapping from a label to the sample node ids of the set.
            The sets must not overlap.
        windows: Window breakpoints, as for `tskit` statistics, or `None`
            for one window.
        time_windows: Breakpoints of the time windows, or `None` for one
            window with all times.
        span_normalise: Divide by the span with neighbours, in each window.
        time_normalise: Divide by the span with neighbours, in each time
            window.
        progress: Function called with the fraction of the sequence done
            (between 0 and 1) while the trees are swept, in about
            `PROGRESS_STEPS` steps; `None` for no calls.

    Returns:
        Array of the proportions, with the shape (windows, time windows,
        focal nodes, sample sets). The window axis is left out if `windows`
        is `None` and the time window axis if `time_windows` is `None`. It is
        NaN where a focal node has no neighbours.

    Raises:
        ValueError: If a sample is in two sample sets, a focal id is not a
            node of `ts`, or the windows do not span the sequence.
    """
    reference_sets = list(sample_sets.values())
    reference_set_map = np.full(ts.num_nodes, tskit.NULL, dtype=np.int64)
    for k, reference_set in enumerate(reference_sets):
        for u in reference_set:
            if reference_set_map[u] != tskit.NULL:
                raise ValueError("Duplicate value in reference sets")
            reference_set_map[u] = k
    windows_used = windows is not None
    time_windows_used = time_windows is not None
    windows = check_windows(ts, windows)
    num_windows = windows.shape[0] - 1
    time_windows = parse_time_windows(ts, time_windows)
    num_time_windows = time_windows.shape[0] - 1
    focal = check_focal(ts, focal)
    num_sets = len(reference_sets)
    A = np.zeros((num_windows, num_time_windows, len(focal), num_sets))
    norm = np.zeros((num_windows, num_time_windows, len(focal)))

    # Each sample is counted below itself.
    sample_count = np.zeros((ts.num_nodes, num_sets), dtype=np.int64)
    for k, reference_set in enumerate(reference_sets):
        sample_count[np.asarray(reference_set, dtype=np.int64), k] = 1
    parent = np.full(ts.num_nodes, tskit.NULL, dtype=np.int64)
    cursor = np.zeros(3, dtype=np.int64)
    left_position = np.zeros(1)

    def sweep(stop):
        _sweep_trees(
            ts.edges_left,
            ts.edges_right,
            ts.edges_parent,
            ts.edges_child,
            ts.indexes_edge_insertion_order,
            ts.indexes_edge_removal_order,
            ts.sequence_length,
            ts.nodes_time,
            focal,
            reference_set_map,
            windows,
            time_windows,
            parent,
            sample_count,
            cursor,
            left_position,
            stop,
            A,
            norm,
        )

    if progress is None:
        sweep(np.inf)
    else:
        for done in np.linspace(0, 1, PROGRESS_STEPS + 1)[1:-1]:
            sweep(done * ts.sequence_length)
            progress(float(done))
        sweep(np.inf)
        progress(1.0)

    # Reshape norm depending on normalization selected
    # Return NaN when normalisation value is 0
    if span_normalise and time_normalise:
        reshaped_norm = norm.reshape(
            (num_windows, num_time_windows, len(focal), 1)
        )
    elif span_normalise and not time_normalise:
        norm = np.sum(norm, axis=1)
        reshaped_norm = norm.reshape((num_windows, 1, len(focal), 1))
    elif time_normalise and not span_normalise:
        norm = np.sum(norm, axis=0)
        reshaped_norm = norm.reshape((1, num_time_windows, len(focal), 1))

    with np.errstate(invalid="ignore", divide="ignore"):
        A /= reshaped_norm  # pyright: ignore[reportPossiblyUnboundVariable]
    A[np.all(A == 0, axis=3)] = np.nan

    # Remove dimension for windows and/or time_windows if parameter is None
    if not windows_used and time_windows_used:
        A = A.reshape((num_time_windows, len(focal), num_sets))
    elif not time_windows_used and windows_used:
        A = A.reshape((num_windows, len(focal), num_sets))
    elif not windows_used and not time_windows_used:
        A = A.reshape((len(focal), num_sets))
    return A
