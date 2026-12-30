"""The accessible part of a genome: reading, checking and masking.

A statistic such as the nucleotide diversity is a count per base pair, so a
window in which part of the sequence cannot be called (it is not
accessible) is biased unless the count is divided by the accessible length
of the window. The functions here read a list of accessible intervals,
check it, remove the inaccessible part from a tree sequence and measure the
accessible length of windows. Intervals use the coordinates of `tskit`:
counting from 0, with the end not included.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import tskit

from .annotations import read_annotations

Intervals = pd.DataFrame | np.ndarray | Sequence[Sequence[float]]
"""Accessible intervals: a table with the columns `start` and `end`, or an
array or list of `(start, end)` pairs."""


def read_accessible(path: str | Path, sequence: str) -> np.ndarray:
    r"""Read the accessible intervals of one sequence from a BED file.

    Args:
        path: BED file (`.bed`, or `.bed.gz`) that lists the accessible
            regions, one per line: the sequence name, the start (counting
            from 0) and the end (not included).
        sequence: Name of the chromosome or scaffold to keep, as written
            in the first column of the file.

    Returns:
        Data frame with one row per interval, sorted by start, and the
        columns `start` and `end`, as the `accessible` option of the
        statistics plots takes it.

    Raises:
        ValueError: If the file is not a BED file, a line is malformed, or
            the file has no line on `sequence`.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     path = Path(folder) / "callable.bed"
        ...     _ = path.write_text("chr1\t0\t10\nchr1\t20\t30\n")
        ...     read_accessible(path, "chr1").values.tolist()
        [[0.0, 10.0], [20.0, 30.0]]
    """
    suffixes = [suffix.lower() for suffix in Path(path).suffixes]
    if suffixes[-1:] == [".gz"]:
        suffixes = suffixes[:-1]
    if suffixes[-1:] != [".bed"]:
        raise ValueError(
            f"{Path(path).name} is not a BED file: the accessible "
            "intervals are read from a file with the suffix .bed "
            "(or .bed.gz)"
        )
    table = read_annotations(path, sequence)
    return table[["start", "end"]].astype(float).reset_index(drop=True)


def check_accessible(
    ts: tskit.TreeSequence, accessible: Intervals
) -> np.ndarray:
    """Check accessible intervals and return them sorted and merged.

    Overlapping intervals, and intervals that touch, are joined.

    Args:
        ts: Tree sequence the intervals refer to.
        accessible: Intervals as a table with the columns `start` and
            `end`, or as `(start, end)` pairs.

    Returns:
        Array with one `(start, end)` row per interval, increasing and not
        overlapping.

    Raises:
        ValueError: If there is no interval, an interval is not finite or
            does not have its end after its start, or an interval is not
            inside the sequence.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4, span=100).tree_sequence
        >>> check_accessible(ts, [(50, 60), (0, 10), (10, 20)]).tolist()
        [[0.0, 20.0], [50.0, 60.0]]
    """
    return check_intervals(accessible, ts.sequence_length)


def check_intervals(
    accessible: Intervals, sequence_length: float
) -> np.ndarray:
    """Check accessible intervals in a sequence and merge them.

    This is `check_accessible` for a sequence known only by its length.

    Args:
        accessible: Intervals as a table with the columns `start` and
            `end`, or as `(start, end)` pairs.
        sequence_length: Length of the sequence the intervals refer to.

    Returns:
        Array with one `(start, end)` row per interval, increasing and not
        overlapping.

    Raises:
        ValueError: As `check_accessible`.

    Examples:
        >>> check_intervals([(50, 60), (0, 10)], 100).tolist()
        [[0.0, 10.0], [50.0, 60.0]]
    """
    if isinstance(accessible, pd.DataFrame):
        missing = [c for c in ("start", "end") if c not in accessible]
        if missing:
            raise ValueError(f"The accessible intervals need {missing}")
        values = accessible[["start", "end"]].to_numpy(dtype=float)
    else:
        values = np.asarray(accessible, dtype=float)
    if values.size == 0:
        raise ValueError("There is no accessible interval")
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("The accessible intervals are (start, end) pairs")
    starts, ends = values[:, 0], values[:, 1]
    if not (np.isfinite(starts).all() and np.isfinite(ends).all()):
        raise ValueError("The accessible intervals must be finite")
    if (ends <= starts).any():
        raise ValueError("An accessible interval must end after it starts")
    if starts.min() < 0 or ends.max() > sequence_length:
        raise ValueError(
            "An accessible interval is outside the sequence, which is "
            f"0 to {sequence_length}"
        )
    return _merge(starts, ends)


def _merge(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Join overlapping and touching intervals."""
    order = np.argsort(starts, kind="stable")
    starts, ends = starts[order], ends[order]
    reached = np.maximum.accumulate(ends)
    first = np.ones(len(starts), dtype=bool)
    first[1:] = starts[1:] > reached[:-1]
    begin = np.flatnonzero(first)
    return np.column_stack([starts[begin], np.maximum.reduceat(ends, begin)])


def inaccessible_intervals(
    ts: tskit.TreeSequence, accessible: Intervals
) -> np.ndarray:
    """Return the intervals of the sequence that are not accessible.

    Args:
        ts: Tree sequence the intervals refer to.
        accessible: Accessible intervals, as for `check_accessible`.

    Returns:
        Array with one `(start, end)` row per inaccessible interval; no
        rows if all the sequence is accessible.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4, span=100).tree_sequence
        >>> inaccessible_intervals(ts, [(10, 20), (50, 100)]).tolist()
        [[0.0, 10.0], [20.0, 50.0]]
    """
    merged = check_accessible(ts, accessible)
    starts = np.append(0.0, merged[:, 1])
    ends = np.append(merged[:, 0], ts.sequence_length)
    keep = starts < ends
    return np.column_stack([starts[keep], ends[keep]])


def mask_inaccessible(
    ts: tskit.TreeSequence, accessible: Intervals
) -> tskit.TreeSequence:
    """Remove the inaccessible part of a tree sequence.

    The edges and the sites in the inaccessible intervals are deleted. The
    sequence keeps its length, so that positions and windows stay the same,
    and the nodes are not simplified.

    Args:
        ts: Tree sequence to mask.
        accessible: Accessible intervals, as for `check_accessible`.

    Returns:
        The masked tree sequence; `ts` itself if all of it is accessible.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4, span=100).tree_sequence
        >>> mask_inaccessible(ts, [(0, 50)]).num_edges
        6
    """
    inaccessible = inaccessible_intervals(ts, accessible)
    if len(inaccessible) == 0:
        return ts
    return ts.delete_intervals(
        inaccessible, simplify=False, record_provenance=False
    )


def positions_inside(
    accessible: np.ndarray, positions: np.ndarray
) -> np.ndarray:
    """Tell which positions lie in an accessible interval.

    Args:
        accessible: Sorted, non-overlapping `(start, end)` intervals, as
            returned by `check_accessible`.
        positions: Positions in base pairs.

    Returns:
        One boolean per position. An interval includes its start and not
        its end, as in tskit.

    Examples:
        >>> accessible = np.array([[0.0, 5.0], [8.0, 10.0]])
        >>> positions_inside(accessible, np.array([1, 5, 8, 9])).tolist()
        [True, False, True, True]
    """
    before = np.searchsorted(accessible[:, 0], positions, side="right") - 1
    return (before >= 0) & (positions < accessible[:, 1][before])


def accessible_lengths(
    accessible: Intervals, breakpoints: Sequence[float] | np.ndarray
) -> np.ndarray:
    """Measure the accessible length of each window.

    Args:
        accessible: Sorted, non-overlapping `(start, end)` intervals, as
            returned by `check_accessible`.
        breakpoints: Increasing window breakpoints.

    Returns:
        One length per window (`len(breakpoints) - 1` values), in base
        pairs.

    Examples:
        >>> accessible_lengths([(0, 10), (30, 40)], [0, 20, 50]).tolist()
        [10.0, 10.0]
    """
    if isinstance(accessible, pd.DataFrame):
        accessible = accessible[["start", "end"]]
    intervals = np.asarray(accessible, dtype=float).reshape(-1, 2)
    before = np.append(0.0, np.cumsum(np.diff(intervals, axis=1)[:, 0]))[:-1]
    inside = before + (intervals[:, 1] - intervals[:, 0])
    edges = intervals.ravel()
    covered = np.column_stack([before, inside]).ravel()
    reached = np.interp(np.asarray(breakpoints, dtype=float), edges, covered)
    return np.diff(reached)
