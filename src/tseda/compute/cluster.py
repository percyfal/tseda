"""Hierarchical clustering of the rows of a matrix."""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist, squareform

METHODS = ("average", "complete", "single", "weighted", "ward")
SEGMENT_COLUMNS = ["position0", "height0", "position1", "height1"]

# `scipy` places leaf `i` of a dendrogram at 10 * i + 5.
_LEAF_SPACING = 10.0
_FIRST_LEAF = 5.0


class Clustering(NamedTuple):
    """The result of clustering the rows of a matrix.

    Attributes:
        order: Positions of the rows of the matrix, in the order of the
            leaves of the dendrogram; rows that are close are next to each
            other.
        segments: The line segments of the dendrogram: one row for each,
            with the columns `position0`, `height0`, `position1` and
            `height1`. A position is along the leaves, where leaf `i` (the
            row `order[i]` of the matrix) is at `i + 0.5`, the centre of its
            category; a height is the distance at which the branches
            join, 0 at the leaves.
    """

    order: list[int]
    segments: pd.DataFrame


def cluster_matrix(
    matrix: pd.DataFrame,
    method: str = "average",
    precomputed: bool = False,
) -> Clustering:
    """Cluster the rows of a matrix hierarchically.

    The rows are clustered by the euclidean distance between them, or, if
    `precomputed` is true, by the values of a square matrix of distances
    (such as Fst between sample sets). The leaves are put in the order that
    keeps the distance between neighbours smallest (optimal leaf ordering).
    Values that are not finite are zero when rows are compared, so that a
    column without variation, which is NaN after a Z-score, does not
    separate rows.

    In a square matrix of distances a value that is missing or infinite
    between two different rows is taken to be the largest finite distance,
    so that the rows are as far apart as any, the diagonal is 0, and the two
    triangles are averaged, so that the matrix is symmetric.

    Args:
        matrix: Rows to cluster, one per label of the index, with the
            values to compare in the columns (or the distances, if
            `precomputed`).
        method: How the distance between clusters is found; one of
            `METHODS`. "ward" needs euclidean distances, so it cannot be
            used with `precomputed`.
        precomputed: Whether `matrix` is a square matrix of distances
            between its rows. A negative value (an Fst estimate can be
            negative) is taken as 0 for the clustering; `matrix` is not
            changed.

    Returns:
        The order of the rows and the segments of the dendrogram. With no
        row, or one, the order is unchanged and there are no segments.

    Raises:
        ValueError: If `method` is not one of `METHODS`, "ward" is used with
            `precomputed`, or `precomputed` is true and the matrix is not
            square.

    Examples:
        >>> data = pd.DataFrame(
        ...     [[0.0, 0.0], [5.0, 5.0], [0.1, 0.0], [5.1, 5.0]],
        ...     index=["a", "c", "b", "d"],
        ... )
        >>> result = cluster_matrix(data)
        >>> names = [data.index[i] for i in result.order]
        >>> {frozenset(names[:2]), frozenset(names[2:])} == {
        ...     frozenset("ab"),
        ...     frozenset("cd"),
        ... }
        True
        >>> result.segments.shape
        (9, 4)
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; use one of {METHODS}")
    if precomputed and method == "ward":
        raise ValueError("Method 'ward' needs euclidean distances")
    if precomputed and matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"A matrix of distances must be square, got shape {matrix.shape}"
        )
    count = matrix.shape[0]
    if count <= 1:
        return Clustering(list(range(count)), _empty_segments())
    values = matrix.to_numpy(dtype=float)
    if precomputed:
        distances = squareform(_symmetric_distances(values), checks=False)
    else:
        distances = pdist(
            np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        )
    tree = hierarchy.linkage(distances, method=method)
    tree = hierarchy.optimal_leaf_ordering(tree, distances)
    drawing = hierarchy.dendrogram(tree, no_plot=True)
    return Clustering(
        [int(leaf) for leaf in drawing["leaves"]],
        _segments(drawing["icoord"], drawing["dcoord"]),
    )


def _symmetric_distances(values: np.ndarray) -> np.ndarray:
    """Return a symmetric matrix of finite, non-negative distances.

    The diagonal is zero, and a negative value is taken as 0, as `scipy`
    refuses negative distances.
    """
    finite = np.isfinite(values)
    off_diagonal = ~np.eye(len(values), dtype=bool)
    largest = values[finite & off_diagonal].max(initial=0.0)
    filled = np.where(finite, values, largest)
    symmetric = np.clip((filled + filled.T) / 2, 0.0, None)
    np.fill_diagonal(symmetric, 0.0)
    return symmetric


def _segments(icoord, dcoord) -> pd.DataFrame:
    """Turn the U shapes of `scipy` into segments along the leaves."""
    rows = []
    for positions, heights in zip(icoord, dcoord, strict=True):
        along = (np.asarray(positions) - _FIRST_LEAF) / _LEAF_SPACING + 0.5
        for i in range(3):
            rows.append([along[i], heights[i], along[i + 1], heights[i + 1]])
    return pd.DataFrame(rows, columns=SEGMENT_COLUMNS)


def _empty_segments() -> pd.DataFrame:
    return pd.DataFrame(
        {column: pd.Series(dtype=float) for column in SEGMENT_COLUMNS}
    )
