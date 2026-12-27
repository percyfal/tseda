"""Weights of the unrooted topologies that relate groups of samples.

This follows the topology weighting of Martin and Van Belleghem (2017),
implemented in the program Twisst: for a tree whose samples belong to
groups, the weight of a topology is the fraction of the sets of samples
with one sample from each group whose subtree has that topology.

References:
    Martin SH, Van Belleghem SM (2017). Exploring evolutionary
    relationships across the genome using topology weighting. Genetics
    206(1):429-438. doi:10.1534/genetics.116.194720
"""

from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import pandas as pd
import tskit
from tskit.combinatorics import RankTree

from ._checks import check_disjoint, check_sample_sets
from .stats import Windows, window_breakpoints

MIN_GROUPS = 4
MAX_GROUPS = 5
UNRESOLVED = "unresolved"
NEWICK_RESERVED = "(),:;[]'"

# The clusters of an unrooted topology: the groups below each internal
# node, on the side that does not hold the last group.
Clusters = frozenset[frozenset[int]]


def _clusters(tree: tskit.Tree, num_groups: int) -> Clusters:
    """Return the identity of the unrooted topology of a tree.

    Leaf `i` of the tree is group `i`. Every internal node other than the
    root splits the leaves in two; a split that leaves one group alone is
    trivial and is dropped. The rest are kept as the side without the last
    group, so that two rooted trees give the same clusters exactly when
    they are the same unrooted tree.
    """
    everything = frozenset(range(num_groups))
    clusters = set()
    for node in tree.nodes():
        if tree.is_internal(node) and node != tree.root:
            side = frozenset(int(leaf) for leaf in tree.leaves(node))
            if num_groups - 1 in side:
                side = everything - side
            if 2 <= len(side) <= num_groups - 2:
                clusters.add(side)
    return frozenset(clusters)


def _newick_name(name: Hashable) -> str:
    """Write a sample set name as a newick label.

    A name with a character that has a meaning in newick (a comma,
    parenthesis, colon, semicolon, bracket, quote or white space) is put
    in single quotes, and a quote in it is doubled.
    """
    text = str(name)
    if any(char in text for char in NEWICK_RESERVED) or any(
        char.isspace() for char in text
    ):
        return "'" + text.replace("'", "''") + "'"
    return text


def _render(leaves: frozenset[int], clusters: Clusters, names: list) -> str:
    """Write the groups below a cluster as a newick string."""
    inside = [c for c in clusters if c < leaves]
    maximal = [c for c in inside if not any(c < other for other in inside)]
    covered = frozenset().union(*maximal) if maximal else frozenset()
    parts = {min(c): _render(c, clusters, names) for c in maximal}
    for leaf in leaves - covered:
        parts[leaf] = _newick_name(names[leaf])
    return "(" + ",".join(parts[key] for key in sorted(parts)) + ")"


def _label(clusters: Clusters, names: list) -> str:
    """Write an unrooted topology as newick, as Twisst does.

    The last group is placed beside the rest, so that the topology of four
    groups A, B, C and D is written `((A,B),C,D)`.
    """
    rest = frozenset(range(len(names) - 1))
    inner = _render(rest, clusters, names)
    return inner[:-1] + "," + _newick_name(names[-1]) + ")"


def _all_topologies(names: list) -> dict[Clusters, str]:
    """Return every fully resolved unrooted topology, with its label."""
    num_groups = len(names)
    found = {}
    for tree in tskit.all_trees(num_groups):
        if any(tree.num_children(node) > 2 for node in tree.nodes()):
            continue  # not fully resolved
        clusters = _clusters(tree, num_groups)
        found[clusters] = _label(clusters, names)
    return dict(sorted(found.items(), key=lambda item: item[1]))


def _tree_weights(
    tree: tskit.Tree,
    sample_sets: list[list[int]],
    columns: dict[Clusters, int],
    cache: dict,
) -> np.ndarray:
    """Return the weight of each topology in one tree.

    The last entry holds the weight of the subtrees that are not fully
    resolved (a node with more than two children). `tskit` counts only the
    sets of samples that are below one root, so when the samples of the
    groups are spread over several roots the weights are fractions of the
    sets that are counted. The result is None if none is counted.
    """
    num_groups = len(sample_sets)
    counts = tree.count_topologies(sample_sets).topologies[
        tuple(range(num_groups))
    ]
    weights = np.zeros(len(columns) + 1)
    for rank, count in counts.items():
        if rank not in cache:
            rooted = RankTree.unrank(num_groups, rank).to_tsk_tree()
            cache[rank] = columns.get(_clusters(rooted, num_groups), -1)
        weights[cache[rank]] += count
    total = weights.sum()
    return weights / total if total > 0 else None


def _trees_in_window(
    breaks: np.ndarray, start: float, end: float, max_trees: int
) -> tuple[np.ndarray, np.ndarray]:
    """Choose the trees that stand for a window, and their weights.

    A window that overlaps at most `max_trees` trees uses all of them,
    weighted by the length of the window that each covers. A window with
    more uses `max_trees` positions at equal distances, weighted by how
    many positions fall in each tree.
    """
    first = np.searchsorted(breaks, start, side="right") - 1
    last = np.searchsorted(breaks, end, side="left") - 1
    if last - first + 1 <= max_trees:
        index = np.arange(first, last + 1)
        covered = np.minimum(breaks[index + 1], end) - np.maximum(
            breaks[index], start
        )
        return index, covered
    positions = (
        start + (np.arange(max_trees) + 0.5) * (end - start) / max_trees
    )
    hits = np.searchsorted(breaks, positions, side="right") - 1
    index, count = np.unique(hits, return_counts=True)
    return index, count.astype(float)


def _check_groups(sample_sets: Mapping[Hashable, Sequence[int]]) -> None:
    """Check that the groups can be compared."""
    check_sample_sets(sample_sets)
    check_disjoint(sample_sets)
    seen: dict[str, Hashable] = {}
    for key in sample_sets:
        if str(key) in seen:
            raise ValueError(
                f"Sample sets {seen[str(key)]!r} and {key!r} have the same "
                f"name, {str(key)!r}, when written as text"
            )
        seen[str(key)] = key
    if not MIN_GROUPS <= len(sample_sets) <= MAX_GROUPS:
        raise ValueError(
            f"Between {MIN_GROUPS} and {MAX_GROUPS} sample sets are needed "
            f"to weight unrooted topologies, got {len(sample_sets)}"
        )


def topology_weights(
    ts: tskit.TreeSequence,
    sample_sets: Mapping[Hashable, Sequence[int]],
    windows: Windows = None,
    trees_per_window: int = 50,
) -> pd.DataFrame:
    """Weight the unrooted topologies that relate the sample sets.

    The weight of a topology in a tree is the fraction of the sets of
    samples with one sample from each sample set whose subtree has that
    topology (Martin and Van Belleghem, 2017). The weight in a window is
    the mean over the trees of the window, weighted by the length that each
    tree covers. Counting is done with `tskit.Tree.count_topologies`, which
    takes about 20 ms per tree for four sample sets, so a window that
    overlaps more than `trees_per_window` trees is estimated from that many
    positions at equal distances. This weighting by span is not part of
    Twisst, which takes one tree for each window.

    Args:
        ts: Tree sequence to analyse.
        sample_sets: Mapping from a label to the sample node ids in that
            set. Between four and five non-empty sample sets that do not
            overlap; with three, there is only one unrooted topology.
        windows: Number of equal-width windows, explicit breakpoints, or
            `None` for one window spanning the sequence.
        trees_per_window: The most trees to count in a window; at least 1.

    Returns:
        Data frame with one row per window, indexed by window start, and
        one column per unrooted topology, written as newick with the
        labels of `sample_sets` (`((A,B),C,D)`; the last set is beside the
        rest). The columns are all the fully resolved topologies, sorted by
        name, so they are the same in every window. Each row sums to 1. A
        column `unresolved` is added if some subtree has a node with more
        than two children. A name with a character that has a meaning in
        newick is put in quotes. A window in which no tree has any counted
        set of samples is NaN (see below).

    Note:
        `tskit` counts only the sets of samples that are below one root of
        a tree. If the samples of the groups are spread over several roots
        (a tree that is not fully joined), the weights of that tree are
        fractions of the sets that are counted, so they still sum to 1; a
        tree with no counted set is left out of the mean of its window.

    Raises:
        ValueError: If there are too few or too many sample sets, a set is
            empty, sets overlap, two names are the same when written as
            text, a node is not a sample, or `trees_per_window` is less
            than 1.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(8).tree_sequence
        >>> sets = {"A": [0], "B": [2], "C": [4], "D": [6]}
        >>> weights = topology_weights(ts, sets)
        >>> weights.iloc[0].to_dict()
        {'((A,B),C,D)': 1.0, '((A,C),B,D)': 0.0, '(A,(B,C),D)': 0.0}
    """
    _check_groups(sample_sets)
    if trees_per_window < 1:
        raise ValueError("At least one tree per window is required")
    names = list(sample_sets)
    groups = [list(samples) for samples in sample_sets.values()]
    topologies = _all_topologies(names)
    columns = {clusters: i for i, clusters in enumerate(topologies)}
    breakpoints = window_breakpoints(ts, windows)
    breaks = ts.breakpoints(as_array=True)
    rank_column: dict = {}
    per_tree: dict[int, np.ndarray | None] = {}
    cursor = ts.first()
    table = np.full((len(breakpoints) - 1, len(columns) + 1), np.nan)
    for row in range(len(breakpoints) - 1):
        index, weight = _trees_in_window(
            breaks, breakpoints[row], breakpoints[row + 1], trees_per_window
        )
        for i in index:
            if i not in per_tree:
                cursor.seek_index(int(i))
                per_tree[i] = _tree_weights(
                    cursor, groups, columns, rank_column
                )
        counted = [k for k, i in enumerate(index) if per_tree[i] is not None]
        if counted:
            values = np.array([per_tree[index[k]] for k in counted])
            table[row] = weight[counted] @ values / weight[counted].sum()
    labels = list(topologies.values())
    if np.any(table[:, -1] > 0):
        labels.append(UNRESOLVED)
    else:
        table = table[:, :-1]
    return pd.DataFrame(table, index=breakpoints[:-1], columns=labels)
