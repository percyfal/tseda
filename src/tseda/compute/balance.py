"""Tree balance indexes of sample sets, per tree and in windows.

The balance of a tree is how evenly it branches: a tree in which every
split is into two equal halves is balanced, a comb is not. `tskit` has four
indexes for a local tree, and this module computes them for the genealogy of
the samples of each sample set (the tree sequence simplified to the samples
of the set), for every local tree, and averages them over genomic windows.

`tree_balance` and `balance_tables` do the work on the trees, once, and
`window_means` and `defined_fractions` then summarise the tables, so a window
size can change without computing the trees again.

The indexes are not defined for every tree, and then they are `NaN`: B2
needs a tree with one root, and Colless needs one root and a tree in which
every node has two children, which trees inferred from data seldom are.
"""

from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import pandas as pd
import tskit

from ._checks import check_sample_sets
from ._labels import key_index
from .accessibility import (
    Intervals,
    accessible_lengths,
    check_intervals,
    positions_inside,
)
from .stats import Windows, window_breakpoints

BALANCE_STATS = ("sackin", "b1", "b2", "colless")
"""Names of the balance indexes, in the order of the columns of a table."""

_METHODS = {
    "sackin": "sackin_index",
    "b1": "b1_index",
    "b2": "b2_index",
    "colless": "colless_index",
}
_NEEDS_ONE_ROOT = ("b2", "colless")


def _check_samples(ts: tskit.TreeSequence, samples: Sequence[int]) -> list:
    """Return the sample nodes as a list, or raise `ValueError`."""
    nodes = [int(node) for node in samples]
    if len(nodes) == 0:
        raise ValueError("A sample set must not be empty")
    if min(nodes) < 0 or max(nodes) >= ts.num_nodes:
        raise ValueError(
            f"Sample nodes must be between 0 and {ts.num_nodes - 1}"
        )
    if len(set(nodes)) != len(nodes):
        raise ValueError("A node occurs more than once in a sample set")
    return nodes


def _tree_values(tree: tskit.Tree) -> list[float]:
    """Return the four indexes of a tree, `NaN` where it has none."""
    values = []
    for stat in BALANCE_STATS:
        if stat in _NEEDS_ONE_ROOT and tree.num_roots != 1:
            values.append(np.nan)
            continue
        try:
            values.append(float(getattr(tree, _METHODS[stat])()))
        except tskit.LibraryError:
            values.append(np.nan)  # for example Colless of a polytomy
    return values


def tree_balance(
    ts: tskit.TreeSequence, samples: Sequence[int]
) -> pd.DataFrame:
    """Compute the balance indexes of every local tree of some samples.

    The tree sequence is simplified to `samples`, so each tree is the tree
    of those samples alone, and its root is their most recent common
    ancestor. Where the samples have not found a common ancestor the tree
    has several roots: Sackin and B1 are then summed over the roots, as
    `tskit` defines them, and B2 and Colless are `NaN`.

    The indexes are those of `tskit.Tree`: `sackin` (the sum of the depths
    of the leaves), `b1`, `b2` (the Shannon entropy of the probability of
    reaching each leaf by a random walk from the root, base 10) and
    `colless` (the sum over the nodes of the difference between the leaf
    counts of the two children). They grow with the number of samples, so
    values of sets of different size are not comparable as they are. With
    fewer than four samples there is only one shape of tree, and the values
    do not vary.

    Args:
        ts: Tree sequence to analyse.
        samples: Node ids of the samples; at least one, no repeats.

    Returns:
        One row per tree of the simplified tree sequence, with the
        columns `left` and `right` (the interval of the tree) and one column
        per name in `BALANCE_STATS`. An index that is not defined for a
        tree is `NaN`. A single sample has no tree to measure: the result
        is one row over the whole sequence, with `NaN` values.

    Raises:
        ValueError: If `samples` is empty, has a repeat or has a node that
            is not in `ts`.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(8).tree_sequence
        >>> table = tree_balance(ts, range(8))
        >>> table[["left", "right", "sackin", "colless"]].to_dict("records")
        [{'left': 0.0, 'right': 1.0, 'sackin': 24.0, 'colless': 0.0}]
    """
    nodes = _check_samples(ts, samples)
    columns = ["left", "right", *BALANCE_STATS]
    if len(nodes) < 2:
        row = [0.0, ts.sequence_length, *[np.nan] * len(BALANCE_STATS)]
        return pd.DataFrame([row], columns=columns)
    simple = ts.simplify(
        nodes,
        filter_sites=False,
        filter_populations=False,
        filter_individuals=False,
    )
    table = np.empty((simple.num_trees, len(columns)))
    for index, tree in enumerate(simple.trees()):
        table[index, :2] = tree.interval
        table[index, 2:] = _tree_values(tree)
    return pd.DataFrame(table, columns=columns)


def balance_tables(
    ts: tskit.TreeSequence, sample_sets: Mapping[Hashable, Sequence[int]]
) -> dict[Hashable, pd.DataFrame]:
    """Compute the balance table of each sample set.

    Args:
        ts: Tree sequence to analyse.
        sample_sets: Mapping from a label to the sample node ids of the
            set. Sets may overlap.

    Returns:
        The result of `tree_balance` for each set, with the keys of
        `sample_sets` in their order.

    Raises:
        ValueError: If there is no sample set, or a set is empty, repeats a
            node or has a node that is not in `ts`.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(8).tree_sequence
        >>> tables = balance_tables(ts, {"a": [0, 1, 2, 3], "b": [4, 5]})
        >>> {key: table.sackin.tolist() for key, table in tables.items()}
        {'a': [8.0], 'b': [2.0]}
    """
    check_sample_sets(sample_sets)
    return {
        key: tree_balance(ts, samples) for key, samples in sample_sets.items()
    }


def _check_stat(stat: str) -> None:
    """Raise `ValueError` if `stat` is not a balance index."""
    if stat not in BALANCE_STATS:
        raise ValueError(
            f"Unsupported balance index {stat!r}; use {BALANCE_STATS}"
        )


def _window_mean(
    table: pd.DataFrame,
    breakpoints: np.ndarray,
    stat: str,
    accessible: np.ndarray | None = None,
) -> np.ndarray:
    """Return the mean of `stat` in each window, weighted by span."""
    lefts = table["left"].to_numpy()
    values = table[stat].to_numpy()
    end = table["right"].iloc[-1]
    cuts = np.append(lefts, end)
    if accessible is not None:
        cuts = np.union1d(cuts, accessible.ravel())
    pieces = np.union1d(cuts, breakpoints)
    starts = pieces[:-1]
    in_windows = (starts >= breakpoints[0]) & (starts < breakpoints[-1])
    in_sequence = (starts >= lefts[0]) & (starts < end)
    keep = in_windows & in_sequence
    if accessible is not None:
        keep &= positions_inside(accessible, starts)
    starts, lengths = starts[keep], np.diff(pieces)[keep]
    tree = np.searchsorted(lefts, starts, side="right") - 1
    window = np.searchsorted(breakpoints, starts, side="right") - 1
    value = values[tree]
    weight = np.where(np.isnan(value), 0.0, lengths)
    size = len(breakpoints) - 1
    total = np.bincount(
        window, weights=weight * np.nan_to_num(value), minlength=size
    )
    span = np.bincount(window, weights=weight, minlength=size)
    mean = np.full(size, np.nan)
    np.divide(total, span, out=mean, where=span > 0)
    return mean


def _accessible_of(
    table: pd.DataFrame, accessible: Intervals | None
) -> np.ndarray | None:
    """Check the intervals against the sequence of a table."""
    if accessible is None:
        return None
    return check_intervals(accessible, table["right"].iloc[-1])


def window_means(
    tables: Mapping[Hashable, pd.DataFrame],
    breakpoints: Sequence[float] | np.ndarray,
    stat: str = "sackin",
    accessible: Intervals | None = None,
) -> pd.DataFrame:
    """Average a balance index over windows.

    The mean is weighted by span: a tree counts for the length of it that
    lies in the window, so a tree that a window edge cuts counts only for
    the part inside. Trees where the index is not defined are left out, and
    a window in which it is defined nowhere is `NaN`.

    With `accessible`, only the accessible part of each tree counts. The
    trees themselves are not changed: the index of a tree is that of the
    whole tree, and a window without accessible sequence is `NaN`.

    Args:
        tables: The result of `balance_tables`: a table of `tree_balance`
            for each sample set. All must cover the same sequence.
        breakpoints: Increasing window breakpoints. They need not cover
            the sequence: what lies outside the first and the last one is
            not counted, and neither is what lies outside the sequence.
        stat: Name of the index; one of `BALANCE_STATS`.
        accessible: Accessible intervals, as for `check_accessible`, or
            `None` to count all of the sequence.

    Returns:
        One row per window, indexed by window start, and one column per
        sample set, labelled by the keys of `tables`.

    Raises:
        ValueError: If `stat` is not an index, there is no table, or the
            intervals are not valid for the sequence of the tables.

    Examples:
        >>> ts = tskit.Tree.generate_comb(4, span=4).tree_sequence
        >>> tables = balance_tables(ts, {"a": [0, 1, 2, 3]})
        >>> window_means(tables, [0, 2, 4], "colless")["a"].tolist()
        [3.0, 3.0]
        >>> window_means(tables, [0, 2, 4], "colless", [(0, 2)])["a"]
        0.0    3.0
        2.0    NaN
        Name: a, dtype: float64
    """
    _check_stat(stat)
    if len(tables) == 0:
        raise ValueError("At least one table is required")
    breakpoints = np.asarray(breakpoints, dtype=float)
    columns = {
        key: _window_mean(
            table, breakpoints, stat, _accessible_of(table, accessible)
        )
        for key, table in tables.items()
    }
    return pd.DataFrame(
        columns, index=breakpoints[:-1], columns=key_index(tables)
    )


def _tree_lengths(
    table: pd.DataFrame, accessible: np.ndarray | None
) -> np.ndarray:
    """Return the length of each tree, or of its accessible part."""
    if accessible is None:
        return (table["right"] - table["left"]).to_numpy()
    edges = np.append(table["left"].to_numpy(), table["right"].iloc[-1])
    return accessible_lengths(accessible, edges)


def defined_fractions(
    tables: Mapping[Hashable, pd.DataFrame],
    stat: str = "sackin",
    accessible: Intervals | None = None,
) -> pd.Series:
    """Give the fraction of the sequence where a balance index is defined.

    Args:
        tables: The result of `balance_tables`.
        stat: Name of the index; one of `BALANCE_STATS`.
        accessible: Accessible intervals, as for `check_accessible`, or
            `None` to count all of the sequence. Then the fraction is of
            the accessible sequence.

    Returns:
        The fraction, by length, of the trees in which the index is not
        `NaN`, for each sample set; 0 if it is defined nowhere.

    Raises:
        ValueError: If `stat` is not an index, there is no table, or the
            intervals are not valid for the sequence of the tables.

    Examples:
        >>> ts = tskit.Tree.generate_star(4).tree_sequence
        >>> tables = balance_tables(ts, {"a": [0, 1, 2, 3]})
        >>> defined_fractions(tables, "colless").tolist()
        [0.0]
        >>> defined_fractions(tables, "sackin").tolist()
        [1.0]
        >>> ts = tskit.Tree.generate_balanced(4, span=4).tree_sequence
        >>> tables = balance_tables(ts, {"a": [0, 1, 2, 3]})
        >>> defined_fractions(tables, "colless", [(0, 2)]).tolist()
        [1.0]
    """
    _check_stat(stat)
    if len(tables) == 0:
        raise ValueError("At least one table is required")
    fractions = []
    for table in tables.values():
        length = _tree_lengths(table, _accessible_of(table, accessible))
        defined = length[table[stat].notna().to_numpy()].sum()
        fractions.append(float(defined / length.sum()))
    return pd.Series(fractions, index=key_index(tables), dtype=float)


def windowed_balance(
    ts: tskit.TreeSequence,
    sample_sets: Mapping[Hashable, Sequence[int]],
    stat: str = "sackin",
    windows: Windows = None,
) -> pd.DataFrame:
    """Compute a balance index of each sample set in genomic windows.

    This is `balance_tables` followed by `window_means`; use those two to
    change the windows or the index without computing the trees again.

    Args:
        ts: Tree sequence to analyse.
        sample_sets: Mapping from a label to the sample node ids of the set.
        stat: Name of the index; one of `BALANCE_STATS`.
        windows: Number of equal-width windows, explicit breakpoints, or
            `None` for one window spanning the sequence.

    Returns:
        One row per window, indexed by window start, and one column per
        sample set, as in `window_means`.

    Raises:
        ValueError: If `stat` is not an index, the windows are not valid
            for `ts`, there is no sample set, or a set is empty, repeats a
            node or has a node that is not in `ts`.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(8, span=2).tree_sequence
        >>> table = windowed_balance(ts, {"a": range(8)}, "b2", windows=2)
        >>> table["a"].round(3).tolist()
        [0.903, 0.903]
    """
    _check_stat(stat)
    breakpoints = window_breakpoints(ts, windows)
    return window_means(balance_tables(ts, sample_sets), breakpoints, stat)
