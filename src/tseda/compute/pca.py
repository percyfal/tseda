"""Principal component analysis of samples."""

from collections.abc import Hashable, Mapping, Sequence
from itertools import pairwise
from typing import NamedTuple

import numpy as np
import pandas as pd
import tskit
from scipy.linalg import orthogonal_procrustes


def sample_pca(
    ts: tskit.TreeSequence,
    sample_sets: Mapping[Hashable, Sequence[int]],
    num_components: int = 4,
    centre: bool = True,
    random_seed: int = 0,
    time_window: tuple[float, float] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Compute the principal components of the samples in sample sets.

    Thin wrapper around `tskit.TreeSequence.pca`: the samples are the
    nodes of the sample sets, so no individuals are needed. The relatedness
    is that of the branches of the trees (`tskit` does not support the
    sites in this method). The algorithm is randomised; a
    fixed `random_seed` makes the result reproducible.

    With `time_window` the relatedness is measured using only the part of
    the branches inside that window of time (see `tskit.TreeSequence.pca`).

    Args:
        ts: Tree sequence to analyse.
        sample_sets: Mapping from sample set key to sample node ids. The
            sets must not overlap and their nodes must be samples.
        num_components: Number of components to compute. It is reduced to
            one less than the number of samples if that is smaller, which
            is the most that `tskit` computes.
        centre: Centre the relatedness matrix before the decomposition.
        random_seed: Seed of the randomised algorithm.
        time_window: Start and end time (start < end) of the part of the
            branches to use, or `None` for all of them.

    Returns:
        Three values. The first is a data frame with one row per sample,
        indexed by node id, in the order of the sample sets and of the
        nodes within a set. Its columns `PC1`, `PC2`, ... hold the
        coordinates on each component and `set` the key of the sample set.
        The second is the array of eigenvalues, one per component. The
        third is the array of the fraction of the total variance that each
        component explains (NaN if the total variance is zero). The total
        variance is the sum of all eigenvalues, which is the trace of the
        relatedness matrix of the samples.

    Raises:
        ValueError: If a node is in two sample sets or occurs twice in one,
            if a node is not a sample, if there are fewer than two samples,
            if `num_components` is less than one, or if `time_window` is
            not two times with 0 <= start < end.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> scores, eigenvalues, explained = sample_pca(
        ...     ts, {"a": [0, 1], "b": [2, 3]}, num_components=2
        ... )
        >>> scores.columns.tolist()
        ['PC1', 'PC2', 'set']
        >>> scores.index.tolist(), scores["set"].tolist()
        ([0, 1, 2, 3], ['a', 'a', 'b', 'b'])
        >>> eigenvalues.shape, explained.shape
        ((2,), (2,))
        >>> bool(0 < explained.sum() <= 1)
        True
    """
    if num_components < 1:
        raise ValueError("num_components must be at least 1")
    window = None if time_window is None else _check_window(time_window)
    nodes = [int(node) for nodes in sample_sets.values() for node in nodes]
    keys = [key for key, members in sample_sets.items() for _ in members]
    if len(set(nodes)) != len(nodes):
        raise ValueError("A node may be in only one sample set, once")
    if len(nodes) < 2:
        raise ValueError("At least two samples are needed for PCA")
    not_samples = [node for node in nodes if not ts.node(node).is_sample()]
    if not_samples:
        raise ValueError(f"Nodes that are not samples: {not_samples}")
    num_components = min(num_components, len(nodes) - 1)
    result = ts.pca(
        num_components,
        samples=np.array(nodes),
        mode="branch",
        centre=centre,
        random_seed=random_seed,
        time_windows=None if window is None else np.array(window),
    )
    columns = [f"PC{i + 1}" for i in range(num_components)]
    scores = pd.DataFrame(result.factors, index=nodes, columns=columns)
    scores["set"] = keys
    eigenvalues = np.asarray(result.eigenvalues)
    total = _total_variance(ts, nodes, centre, window)
    explained = (
        eigenvalues / total if total > 0 else np.full_like(eigenvalues, np.nan)
    )
    return scores, eigenvalues, explained


def _check_window(window: Sequence[float]) -> tuple[float, float]:
    """Return a window of time as two floats, or raise `ValueError`."""
    if len(window) != 2:
        raise ValueError(f"A time window is a start and an end, got {window}")
    start, end = float(window[0]), float(window[1])
    if not 0 <= start < end:
        raise ValueError(f"A time window needs 0 <= start < end, got {window}")
    return start, end


def _cut_at(ts: tskit.TreeSequence, time: float) -> tskit.TreeSequence:
    """Return `ts` with the branches cut at `time` (all of it if later)."""
    return ts if time >= ts.max_root_time else ts.decapitate(time)


def _total_variance(
    ts: tskit.TreeSequence,
    nodes: list[int],
    centre: bool,
    window: tuple[float, float] | None = None,
) -> float:
    """Return the sum of all eigenvalues of the relatedness of the nodes.

    `tskit.TreeSequence.pca` gives only the largest eigenvalues. Their sum
    over all components is the trace of the relatedness matrix, on the
    same scale as the eigenvalues (not divided by the sequence length).
    The trace is found with statistics that keep one value per sample set,
    not one per sample, so that it needs no more memory than the PCA:

    - centred: the sum over the branches of their length times c (n - c) / n,
      where c of the n samples are below the branch. That is (n - 1) / 2
      times the branch diversity of the samples.
    - not centred: the centred trace plus n times the mean relatedness of
      the samples with each other, which is the part that the centring
      takes out.

    Both are sums over the branches of their length times a weight, so for
    a window of time they are the value with the branches cut at its end
    less the value with them cut at its start (`decapitate`).
    """
    if window is not None:
        start, end = window
        upper = _total_variance(_cut_at(ts, end), nodes, centre)
        if start <= 0:
            return upper
        return upper - _total_variance(_cut_at(ts, start), nodes, centre)
    if ts.time_units == tskit.TIME_UNITS_UNCALIBRATED:
        # `pca` accepts such a tree sequence but the statistics refuse to
        # measure branch lengths in it; the trace needs the same lengths.
        tables = ts.dump_tables()
        tables.time_units = tskit.TIME_UNITS_UNKNOWN
        ts = tables.tree_sequence()
    count = len(nodes)
    diversity = ts.diversity([nodes], mode="branch", span_normalise=False)[0]
    trace = float(diversity) * (count - 1) / 2
    if centre:
        return trace
    mean_relatedness = ts.genetic_relatedness(
        [nodes, nodes],
        indexes=[(0, 1)],
        mode="branch",
        centre=False,
        proportion=False,
        span_normalise=False,
    )[0]
    return trace + count * float(mean_relatedness)


class TimePCA(NamedTuple):
    """The principal components of the same samples in slices of time.

    Attributes:
        scores: One row per sample and slice that could be computed,
            indexed by node id (so a node occurs once per slice). The
            columns `PC1`, `PC2`, ... hold the coordinates, `set` the key of
            the sample set and `slice` the number of the slice. With
            alignment, the coordinates of a slice are rotated and reflected
            to be as close as possible to those of the slice before it, so
            the axes are then not the principal components of the slice
            alone.
        slices: One row per slice, indexed by its number, with the columns
            `start` and `end` of the slice and `computed`, which is false
            for a slice without any variance between the samples (it has
            no rows in `scores`), and `num_components`, the number of
            components that have any variance in the slice: the samples of
            a slice that have L distinct lineages in it vary along L - 1
            components. The coordinates on the others are 0 before the
            alignment (and with `align=False`); the alignment rotates all
            the components, so they are not 0 after it.
        explained: One row per slice that was computed, indexed by its
            number, with the columns `PC1`, `PC2`, ...: the fraction of the
            variance of the slice that each of its own principal components
            explains (before any alignment).
    """

    scores: pd.DataFrame
    slices: pd.DataFrame
    explained: pd.DataFrame


#: A component whose eigenvalue is less than this fraction of the largest one
#: has no variance: its coordinates are only noise of the randomised PCA.
NO_VARIANCE = 1e-8


def time_slices(ts: tskit.TreeSequence, num_slices: int) -> np.ndarray:
    """Return the breakpoints of equal slices of the time of a tree sequence.

    Args:
        ts: Tree sequence; the slices span time 0 to its oldest root.
        num_slices: Number of slices.

    Returns:
        Array of `num_slices + 1` increasing times, from 0 to the time of
        the oldest root.

    Raises:
        ValueError: If `num_slices` is less than one or the tree sequence
            has no root older than time 0.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> time_slices(ts, 2).tolist()
        [0.0, 1.0, 2.0]
    """
    if num_slices < 1:
        raise ValueError("num_slices must be at least 1")
    oldest = float(ts.max_root_time)
    if not oldest > 0:
        raise ValueError("The tree sequence has no time to divide in slices")
    return np.linspace(0.0, oldest, num_slices + 1)


def time_pca(
    ts: tskit.TreeSequence,
    sample_sets: Mapping[Hashable, Sequence[int]],
    breakpoints: Sequence[float],
    num_components: int = 4,
    centre: bool = True,
    random_seed: int = 0,
    align: bool = True,
) -> TimePCA:
    """Compute the principal components of samples in slices of time.

    Each slice is a `sample_pca` that uses only the part of the branches
    between two successive breakpoints. The samples are the same in every
    slice. The axes of a PCA are free to flip or to rotate between slices,
    so with `align` each slice is rotated (and reflected) to be as close as
    possible to the one before it that could be computed (orthogonal
    Procrustes analysis of all the components), which keeps the distances
    between the samples of a slice.

    A slice in which the samples have few distinct lineages (samples that
    share the branch material of the window have equal coordinates) has
    fewer components with variance than `num_components`. The components
    without variance would be arbitrary directions, so their coordinates
    are set to 0 and their explained variance to 0, before the alignment;
    `TimePCA.slices` says how many components each slice has.

    Args:
        ts: Tree sequence to analyse.
        sample_sets: Mapping from sample set key to sample node ids, as for
            `sample_pca`.
        breakpoints: Increasing times, at least two, the first not negative;
            slice `i` is from `breakpoints[i]` to `breakpoints[i + 1]`. See
            `time_slices` for equal slices.
        num_components: Number of components, as for `sample_pca`.
        centre: Centre the relatedness matrix, as for `sample_pca`.
        random_seed: Seed of the randomised algorithm.
        align: Align each slice to the one before it.

    Returns:
        The scores, the slices and the explained variance, see `TimePCA`.

    Raises:
        ValueError: For the reasons given for `sample_pca`, or if
            `breakpoints` are not at least two increasing times from 0.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> result = time_pca(
        ...     ts, {"a": [0, 1], "b": [2, 3]}, [0, 1, 2], num_components=2
        ... )
        >>> result.slices["computed"].tolist()
        [True, True]
        >>> result.scores["slice"].unique().tolist()
        [0, 1]
    """
    times = _check_breakpoints(breakpoints)
    nodes = [int(node) for members in sample_sets.values() for node in members]
    parts = []
    explained = {}
    computed = []
    counts = []
    previous = None
    for number, window in enumerate(pairwise(times)):
        scores, eigenvalues, share = sample_pca(
            ts, sample_sets, num_components, centre, random_seed, window
        )
        has_variance = bool(
            np.isfinite(share).all()
            and share.sum() > 0
            and _varies(ts, nodes, window, centre)
        )
        computed.append(has_variance)
        if not has_variance:
            counts.append(0)
            continue
        components = [c for c in scores.columns if c != "set"]
        meaningful = eigenvalues > NO_VARIANCE * eigenvalues.max()
        counts.append(int(meaningful.sum()))
        scores.loc[:, np.array(components)[~meaningful]] = 0.0
        share = np.where(meaningful, share, 0.0)
        if align and previous is not None:
            scores[components] = _align(scores[components], previous)
        previous = scores[components].to_numpy()
        scores["slice"] = number
        parts.append(scores)
        explained[number] = share
    columns = _component_names(num_components, sample_sets)
    slices = pd.DataFrame(
        {
            "start": times[:-1],
            "end": times[1:],
            "computed": computed,
            "num_components": counts,
        }
    )
    return TimePCA(
        scores=_stack(parts, columns),
        slices=slices,
        explained=pd.DataFrame.from_dict(
            explained,
            orient="index",
            columns=columns[:-2],
        ),
    )


def _varies(
    ts: tskit.TreeSequence,
    nodes: list[int],
    window: tuple[float, float],
    centre: bool,
) -> bool:
    """Tell whether the samples differ from each other in a window of time.

    A PCA without centring measures the relatedness about the origin, so it
    finds a share of 1 even when the samples have the same lineage in the
    window and are all at one point. The samples differ if the variance of
    the centred relatedness is more than 0, whether or not `centre` is set.
    """
    if centre:
        return True  # the variance that gave the shares was this one
    return _total_variance(ts, nodes, True, window) > 0


def _check_breakpoints(breakpoints: Sequence[float]) -> np.ndarray:
    """Return the breakpoints as floats, or raise `ValueError`."""
    times = np.asarray(breakpoints, dtype=float)
    if times.ndim != 1 or len(times) < 2:
        raise ValueError("At least two breakpoints are needed")
    if times[0] < 0 or not (np.diff(times) > 0).all():
        raise ValueError("Breakpoints must increase, from 0 or later")
    return times


def _align(scores: pd.DataFrame, reference: np.ndarray) -> np.ndarray:
    """Rotate and reflect `scores` to be closest to `reference`."""
    values = scores.to_numpy()
    rotation, _ = orthogonal_procrustes(values, reference)
    return values @ rotation


def _component_names(
    num_components: int, sample_sets: Mapping[Hashable, Sequence[int]]
) -> list[str]:
    """Return `PC1`, ..., then `set` and `slice`, as in the scores."""
    samples = sum(len(nodes) for nodes in sample_sets.values())
    count = max(min(num_components, samples - 1), 0)
    return [f"PC{i + 1}" for i in range(count)] + ["set", "slice"]


def _stack(parts: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    """Join the scores of the slices, in the order of the slices."""
    if parts:
        return pd.concat(parts)
    return pd.DataFrame(columns=columns, index=pd.Index([], dtype=int))
