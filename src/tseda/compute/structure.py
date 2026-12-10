"""Population structure: genealogical nearest neighbours and Fst."""

import itertools
from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import pandas as pd
import tskit

from ._checks import check_disjoint, check_sample_sets
from ._labels import key_index
from .stats import Mode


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
