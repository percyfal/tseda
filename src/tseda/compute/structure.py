"""Population structure: genealogical nearest neighbours and Fst."""

import itertools
from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import pandas as pd
import tskit

from tseda.gnn import windowed_genealogical_nearest_neighbours

from ._checks import check_disjoint, check_sample_sets
from ._labels import key_index
from .stats import Mode, window_breakpoints


def gnn_mean(
    ts: tskit.TreeSequence,
    sample_sets: Mapping[Hashable, Sequence[int]],
) -> pd.DataFrame:
    """Compute the mean genealogical nearest neighbour (GNN) proportions.

    For every sample, `tskit` gives the proportion of its nearest
    neighbours in the tree that belong to each sample set. This function
    averages those proportions over the samples of each set. The sample
    sets must not overlap.

    Args:
        ts: Tree sequence to analyse.
        sample_sets: Mapping from a label (e.g. a sample set id or name)
            to the sample node ids in that set. Sets must be non-empty.

    Returns:
        Data frame with one row per focal set and one column per
        reference set, both labelled by the keys of `sample_sets` in its
        order. Each row sums to 1, except when a sample has no other
        reference sample to be a neighbour of (for example when there is
        only one sample in total); such samples contribute zero, so a row
        can sum to less than 1.

    Raises:
        ValueError: If there are no sample sets, a sample set is empty, or
            a sample occurs more than once (in one set or in two).

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> gnn_mean(ts, {"a": [0, 1], "b": [2, 3]}).to_numpy().tolist()
        [[1.0, 0.0], [0.0, 1.0]]
    """
    check_sample_sets(sample_sets)
    check_disjoint(sample_sets)
    reference_sets = [list(samples) for samples in sample_sets.values()]
    focal = [node for samples in reference_sets for node in samples]
    gnn = ts.genealogical_nearest_neighbours(focal, reference_sets)
    rows = []
    start = 0
    for samples in reference_sets:
        end = start + len(samples)
        rows.append(gnn[start:end].mean(axis=0))
        start = end
    keys = key_index(sample_sets)
    return pd.DataFrame(np.vstack(rows), index=keys, columns=keys)


def gnn_samples(
    ts: tskit.TreeSequence,
    sample_sets: Mapping[Hashable, Sequence[int]],
) -> pd.DataFrame:
    """Compute the GNN proportions of every sample in the sample sets.

    For each sample, `tskit` gives the proportion of its nearest
    neighbours in the tree that belong to each sample set. Unlike
    `gnn_mean`, nothing is averaged. The sample sets must not overlap.

    Args:
        ts: Tree sequence to analyse.
        sample_sets: Mapping from a label (e.g. a sample set id or name)
            to the sample node ids in that set. Sets must be non-empty.

    Returns:
        Data frame with one row per sample, indexed by sample node id
        (named `"sample"`), and one column per sample set, labelled by the
        keys of `sample_sets`. Rows are ordered by set, in the order of
        `sample_sets`, and within a set in the order given. A row sums to
        1, except when the sample has no other reference sample to be a
        neighbour of; such a row is all zeros.

    Raises:
        ValueError: If there are no sample sets, a sample set is empty, or
            a sample occurs more than once (in one set or in two).

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> df = gnn_samples(ts, {"a": [0, 1], "b": [2, 3]})
        >>> df.index.tolist()
        [0, 1, 2, 3]
        >>> df["a"].tolist()
        [1.0, 1.0, 0.0, 0.0]
    """
    check_sample_sets(sample_sets)
    check_disjoint(sample_sets)
    reference_sets = [list(samples) for samples in sample_sets.values()]
    focal = [node for samples in reference_sets for node in samples]
    gnn = ts.genealogical_nearest_neighbours(focal, reference_sets)
    return pd.DataFrame(
        gnn,
        index=pd.Index(focal, name="sample"),
        columns=key_index(sample_sets),
    )


def gnn_haplotypes(
    ts: tskit.TreeSequence,
    nodes: Sequence[int],
    sample_sets: Mapping[Hashable, Sequence[int]],
    windows: int | Sequence[float] | None = None,
) -> pd.DataFrame:
    """Compute GNN proportions of sample nodes in genomic windows.

    Like `gnn_samples`, but along the genome: for each focal node and
    window, the proportion of its nearest neighbours in each sample set,
    averaged over the trees in the window (weighted by span). Focal nodes
    need not belong to a sample set. The sample sets must not overlap.

    Args:
        ts: Tree sequence to analyse.
        nodes: Focal node ids, e.g. the two nodes of a diploid individual.
        sample_sets: Mapping from a label (e.g. a sample set id or name)
            to the sample node ids in that set. Sets must be non-empty.
        windows: Number of equal-width windows, explicit window
            breakpoints, or `None` for one window spanning the genome.

    Returns:
        Data frame with one row per focal node and window, and one column
        per sample set, labelled by the keys of `sample_sets`. The index
        has levels `node`, `start` and `end`; rows are ordered by node (as
        given) and then by window. A row is NaN where the node has no
        neighbour in the window, e.g. when it is isolated there.

    Raises:
        ValueError: If there are no focal nodes, no sample sets, a sample
            set is empty, a sample occurs more than once, or the windows
            are not valid for `ts`.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> df = gnn_haplotypes(ts, [0, 2], {"a": [0, 1], "b": [2, 3]}, 2)
        >>> df.index.names
        FrozenList(['node', 'start', 'end'])
        >>> df["a"].tolist()
        [1.0, 1.0, 0.0, 0.0]
    """
    check_sample_sets(sample_sets)
    check_disjoint(sample_sets)
    if len(nodes) == 0:
        raise ValueError("At least one focal node is required")
    breakpoints = window_breakpoints(ts, windows)
    focal = list(nodes)
    gnn = windowed_genealogical_nearest_neighbours(
        ts, focal, sample_sets, windows=breakpoints
    )
    # (window, node, set) -> one row per node, then per window.
    values = gnn.transpose(1, 0, 2).reshape(-1, gnn.shape[2])
    index = pd.MultiIndex.from_arrays(
        [
            np.repeat(focal, len(breakpoints) - 1),
            np.tile(breakpoints[:-1], len(focal)),
            np.tile(breakpoints[1:], len(focal)),
        ],
        names=["node", "start", "end"],
    )
    return pd.DataFrame(values, index=index, columns=key_index(sample_sets))


def fst_matrix(
    ts: tskit.TreeSequence,
    sample_sets: Mapping[Hashable, Sequence[int]],
    mode: Mode = "site",
) -> pd.DataFrame:
    """Compute Fst between every pair of sample sets.

    Args:
        ts: Tree sequence to analyse.
        sample_sets: Mapping from a label (e.g. a sample set id or name)
            to the sample node ids in that set. Sets must be non-empty.
        mode: Whether to compute Fst on `"site"` or `"branch"` data.

    Returns:
        Square data frame of Fst values, with rows and columns labelled by
        the keys of `sample_sets` in its order. The matrix is symmetric.
        The diagonal is 0, or NaN where a set has no variation of its own
        (as returned by `tskit` in site mode).

    Raises:
        ValueError: If there are no sample sets or a sample set is empty.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> df = fst_matrix(ts, {"a": [0, 1], "b": [2, 3]}, mode="branch")
        >>> df.shape
        (2, 2)
    """
    check_sample_sets(sample_sets)
    reference_sets = [list(samples) for samples in sample_sets.values()]
    size = len(reference_sets)
    pairs = list(itertools.product(range(size), repeat=2))
    values = ts.Fst(reference_sets, indexes=pairs, mode=mode)
    keys = key_index(sample_sets)
    return pd.DataFrame(
        np.reshape(values, (size, size)), index=keys, columns=keys
    )
