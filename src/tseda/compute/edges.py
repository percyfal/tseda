"""The edges of a tree sequence, by position and time."""

import numpy as np
import pandas as pd
import tskit


def edge_table(
    ts: tskit.TreeSequence,
    use_child_time: bool = False,
    positive_only: bool = False,
) -> pd.DataFrame:
    """List the edges with the time of their parent or child.

    Args:
        ts: Tree sequence whose edges are listed.
        use_child_time: Give the time of the child node of each edge
            instead of the time of its parent.
        positive_only: Leave out the edges whose time is not positive,
            which a log axis cannot show (the children of the samples
            have time 0).

    Returns:
        Data frame with one row per edge, in the order of the edge table,
        and the columns `left`, `right` and `time`.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4, span=10).tree_sequence
        >>> edge_table(ts).shape
        (6, 3)
        >>> edge_table(ts, use_child_time=True, positive_only=True).shape
        (2, 3)
    """
    nodes = ts.edges_child if use_child_time else ts.edges_parent
    table = pd.DataFrame(
        {
            "left": ts.edges_left,
            "right": ts.edges_right,
            "time": ts.nodes_time[nodes],
        }
    )
    if positive_only:
        table = table[table["time"] > 0].reset_index(drop=True)
    return table


def edge_time_breaks(
    times: np.ndarray, num_bins: int = 25, log: bool = True
) -> np.ndarray:
    """Choose time bins for the edges.

    Args:
        times: Times of the edges.
        num_bins: Number of bins.
        log: Make the bins equally wide on a log axis, between the
            youngest positive time and the oldest; otherwise equally wide
            on a linear axis, between the youngest and the oldest.

    Returns:
        Increasing array of `num_bins + 1` breaks. If every time is the
        same, the bins run from that time to twice that time (a linear
        axis: from it to it plus one). The breaks are always finite and
        increasing and include every time: if the times are so close that
        there are not `num_bins` different numbers between them, the
        range is widened.

    Raises:
        ValueError: If `num_bins` is less than one, or there is no time
            to choose the bins by (a log axis needs a positive one).

    Examples:
        >>> edge_time_breaks(np.array([1.0, 10.0, 100.0]), 2).tolist()
        [1.0, 10.0, 100.0]
        >>> edge_time_breaks(np.array([0.0, 4.0]), 2, log=False).tolist()
        [0.0, 2.0, 4.0]
    """
    if num_bins < 1:
        raise ValueError("At least one time bin is required")
    times = np.asarray(times, dtype=float)
    if log:
        times = times[times > 0]
    if len(times) == 0:
        raise ValueError("There are no times to choose the bins by")
    low, high = float(times.min()), float(times.max())
    end = high
    if low == high:
        end = 2 * low if log else low + 1
    if np.isfinite(end):
        breaks = _spread(low, end, num_bins, log)
        if _increasing(breaks):
            return breaks
    return _widened(low, high, num_bins, log)


def _increasing(breaks: np.ndarray) -> bool:
    """Tell whether the breaks are finite and strictly increasing."""
    return bool(np.all(np.isfinite(breaks)) and np.all(np.diff(breaks) > 0))


def _widened(low: float, high: float, num_bins: int, log: bool) -> np.ndarray:
    """Choose breaks for times that are too close for `num_bins` bins.

    The range grows upwards, or downwards if that overflows, until it has
    room for the bins. At the limits of floating point (denormal
    numbers) there is no room, and each break is then the next number
    after the one before it. The breaks include `low` and `high`.
    """
    if log:
        width = 2 * low  # a factor of two
        candidates = [(low, high + width - low), (high / 2, high)]
    else:
        width = max(1.0, abs(low))
        candidates = [(low, high + width), (low - width, high)]
    candidates = [
        (start, end)
        for start, end in candidates
        if np.isfinite([start, end]).all()
        and start <= low
        and end >= high
        and (start > 0 or not log)
    ]
    for start, end in candidates:
        breaks = _spread(start, end, num_bins, log)
        if _increasing(breaks):
            return breaks
    # No room: make each break the next number after the one before.
    breaks = _spread(*candidates[0], num_bins, log)
    for index in range(1, len(breaks)):
        if not breaks[index] > breaks[index - 1]:
            breaks[index] = np.nextafter(breaks[index - 1], np.inf)
    return breaks


def _spread(low: float, high: float, num_bins: int, log: bool) -> np.ndarray:
    """Return `num_bins + 1` breaks from `low` to `high`."""
    # Near the largest number a power of ten may overflow on the way; the
    # breaks are checked afterwards.
    with np.errstate(over="ignore", invalid="ignore"):
        if log:
            return np.geomspace(low, high, num_bins + 1)
        return np.linspace(low, high, num_bins + 1)


def edge_time_histogram(
    table: pd.DataFrame, num_bins: int = 25, log: bool = True
) -> pd.DataFrame:
    """Add up the genomic span of the edges in time bins.

    Args:
        table: The edges, as returned by `edge_table`.
        num_bins: Number of time bins.
        log: Bins equally wide on a log axis (the edges whose time is not
            positive are then left out) or on a linear axis. See
            `edge_time_breaks`.

    Returns:
        Data frame with one row per time bin and the columns `start` and
        `end` (the bin is from `start` up to `end`, the last one
        including it) and `span`, the sum of `right - left` of the edges
        whose time is in the bin. It is empty if there are no edges.

    Raises:
        ValueError: If `num_bins` is less than one.

    Examples:
        >>> table = pd.DataFrame(
        ...     {
        ...         "left": [0.0, 0.0, 5.0],
        ...         "right": [10.0, 5.0, 10.0],
        ...         "time": [1.0, 2.0, 10.0],
        ...     }
        ... )
        >>> edge_time_histogram(table, num_bins=2)["span"].tolist()
        [15.0, 5.0]
    """
    if num_bins < 1:
        raise ValueError("At least one time bin is required")
    times = table["time"].to_numpy(dtype=float)
    span = (table["right"] - table["left"]).to_numpy(dtype=float)
    if log:
        keep = times > 0
        times, span = times[keep], span[keep]
    if len(times) == 0:
        return pd.DataFrame(columns=["start", "end", "span"], dtype=float)
    breaks = edge_time_breaks(times, num_bins, log)
    totals, _ = np.histogram(times, bins=breaks, weights=span)
    return pd.DataFrame(
        {"start": breaks[:-1], "end": breaks[1:], "span": totals}
    )


def edge_coverage(
    table: pd.DataFrame, x_breaks: np.ndarray, time_breaks: np.ndarray
) -> pd.DataFrame:
    """Count the edges that overlap each cell of a grid.

    The grid has the genome on one axis and time on the other. An edge is
    counted in every position bin that it overlaps, in the time bin that
    holds its time. The cost grows with the number of edges and not with
    their span, so it serves a tree sequence with millions of edges.

    Args:
        table: The edges, as returned by `edge_table`.
        x_breaks: Increasing breakpoints of the position bins.
        time_breaks: Increasing breakpoints of the time bins. An edge
            whose time is outside them is not counted; one at the last
            break is counted in the last bin.

    Returns:
        Data frame of integer counts with one row per time bin, indexed
        by the start of the bin, and one column per position bin, labelled
        by its start.

    Raises:
        ValueError: If there are fewer than two breakpoints on an axis, or
            the breakpoints of an axis are not strictly increasing
            (a NaN is not).

    Examples:
        >>> table = pd.DataFrame(
        ...     {
        ...         "left": [0.0, 0.0, 0.0],
        ...         "right": [100.0, 50.0, 100.0],
        ...         "time": [1.0, 5.0, 5.0],
        ...     }
        ... )
        >>> edge_coverage(table, [0, 50, 100], [1, 4, 8]).to_numpy().tolist()
        [[1, 1], [2, 1]]
    """
    x_breaks = np.asarray(x_breaks, dtype=float)
    time_breaks = np.asarray(time_breaks, dtype=float)
    if len(x_breaks) < 2 or len(time_breaks) < 2:
        raise ValueError("At least two breakpoints are required on each axis")
    if not (
        np.all(np.diff(x_breaks) > 0) and np.all(np.diff(time_breaks) > 0)
    ):
        raise ValueError("The breakpoints of each axis must be increasing")
    num_x, num_t = len(x_breaks) - 1, len(time_breaks) - 1
    left = table["left"].to_numpy(dtype=float)
    right = table["right"].to_numpy(dtype=float)
    times = table["time"].to_numpy(dtype=float)
    in_time = (times >= time_breaks[0]) & (times <= time_breaks[-1])
    time_bin = np.searchsorted(time_breaks, times, side="right") - 1
    time_bin = np.minimum(time_bin, num_t - 1)
    # The first and the last position bin that the edge overlaps. An edge
    # [left, right) ends in the bin that holds the points just below
    # `right`, so one that ends on a break does not reach the next bin.
    first = np.searchsorted(x_breaks, left, side="right") - 1
    last = np.searchsorted(x_breaks, right, side="left") - 1
    first = np.maximum(first, 0)
    last = np.minimum(last, num_x - 1)
    keep = in_time & (first <= last)
    # Mark where each edge starts (+1) and where it stops (-1) in its row,
    # then add up along the row.
    width = num_x + 1
    starts = np.bincount(
        time_bin[keep] * width + first[keep], minlength=num_t * width
    )
    stops = np.bincount(
        time_bin[keep] * width + last[keep] + 1, minlength=num_t * width
    )
    marks = (starts - stops).reshape(num_t, width)
    counts = np.cumsum(marks, axis=1)[:, :num_x]
    return pd.DataFrame(counts, index=time_breaks[:-1], columns=x_breaks[:-1])
