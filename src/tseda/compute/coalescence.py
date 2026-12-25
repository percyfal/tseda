"""Rates at which pairs of samples coalesce over time."""

from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import pandas as pd
import tskit

from ._checks import check_disjoint, check_sample_sets


def time_breaks(ts: tskit.TreeSequence, num_bins: int = 20) -> np.ndarray:
    """Choose time bins that are equally wide on a logarithmic axis.

    The first break is the age of the samples and the last is infinity,
    as `tskit` requires. Between the age of the samples and the oldest
    node there are `num_bins` bins; if the samples are younger than one
    time unit, the first of them runs from the age of the samples to one
    time unit and the others have equal width on a log axis. The last bin
    holds what is older than the oldest node.

    Args:
        ts: Tree sequence whose node times set the bins. The samples must
            all have the same age.
        num_bins: Number of bins between the age of the samples and the
            oldest node.

    Returns:
        Increasing array of `num_bins + 2` breaks, the last one infinite.

    Raises:
        ValueError: If `num_bins` is less than one, or the oldest node is
            not older than one time unit.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(8).tree_sequence
        >>> time_breaks(ts, num_bins=2).tolist()
        [0.0, 1.0, 3.0, inf]
    """
    if num_bins < 1:
        raise ValueError("At least one time bin is required")
    age = float(ts.nodes_time[ts.samples()].min())
    oldest = float(ts.max_time)
    start = max(age, 1.0)
    if oldest <= start:
        raise ValueError(
            f"The oldest node (time {oldest}) must be older than {start}"
        )
    if age < start:
        finite = np.concatenate([[age], np.geomspace(start, oldest, num_bins)])
    else:
        finite = np.geomspace(age, oldest, num_bins + 1)
    return np.append(finite, np.inf)


def pair_coalescence_rate(
    ts: tskit.TreeSequence,
    sample_sets: Mapping[Hashable, Sequence[int]],
    pairs: Sequence[tuple[Hashable, Hashable]] | None = None,
    breaks: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Estimate how fast pairs of samples coalesce, in time bins.

    Thin wrapper around `tskit.TreeSequence.pair_coalescence_rates` for the
    whole sequence (one value per bin and pair). A pair `(a, a)` is the
    rate within a sample set, which is the inverse of its haploid
    population size when that is constant in the bin; a pair `(a, b)` is
    the rate between two sets, counted over the pairs of samples with one
    sample in each. A bin where all pairs have already coalesced is NaN.
    The last bin, which runs to infinity, may be infinite.

    Args:
        ts: Tree sequence to analyse. Its node times must be calibrated.
        sample_sets: Mapping from a label to the sample node ids in that
            set. Sets must be non-empty and must not overlap.
        pairs: Pairs of keys of `sample_sets`. By default every set with
            itself, in the order of `sample_sets`.
        breaks: Increasing breaks between the time bins, from the age of
            the samples to infinity; by default `time_breaks(ts)`.

    Returns:
        Data frame with one row per bin, indexed by the start of the bin,
        and one column per pair, labelled by the `(a, b)` tuple of `pairs`.

    Raises:
        ValueError: If the node times are not calibrated, a sample set is
            empty, sample sets overlap, `pairs` is empty or refers to an
            unknown sample set.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> tables = ts.dump_tables()
        >>> tables.time_units = "generations"
        >>> ts = tables.tree_sequence()
        >>> rates = pair_coalescence_rate(
        ...     ts,
        ...     {"a": [0, 1], "b": [2, 3]},
        ...     pairs=[("a", "b")],
        ...     breaks=[0, 1, 2, float("inf")],
        ... )
        >>> rates.columns.tolist()
        [('a', 'b')]
        >>> rates.index.tolist()
        [0.0, 1.0, 2.0]
    """
    check_sample_sets(sample_sets)
    check_disjoint(sample_sets)
    if ts.time_units == tskit.TIME_UNITS_UNCALIBRATED:
        raise ValueError(
            "Coalescence rates need calibrated node times, but the time "
            "units of the tree sequence are uncalibrated"
        )
    if pairs is None:
        pairs = [(key, key) for key in sample_sets]
    if len(pairs) == 0:
        raise ValueError("At least one pair is required")
    position = {key: i for i, key in enumerate(sample_sets)}
    try:
        indexes = [(position[a], position[b]) for a, b in pairs]
    except KeyError as error:
        raise ValueError(f"Unknown sample set {error.args[0]!r}") from error
    edges = time_breaks(ts) if breaks is None else np.asarray(breaks, float)
    values = ts.pair_coalescence_rates(
        edges,
        sample_sets=[list(samples) for samples in sample_sets.values()],
        indexes=indexes,
    )
    return pd.DataFrame(
        np.asarray(values).T,
        index=edges[:-1],
        columns=pd.Index(list(pairs), tupleize_cols=False),
    )


def relative_cross_rate(
    rates: pd.DataFrame, pair: tuple[Hashable, Hashable]
) -> pd.Series:
    """Divide the rate between two sample sets by the rates within them.

    The result is close to one while the two sets are one population, and
    falls towards zero once they are separate. The rate within the sets is
    the mean of the rates within each of them.

    Args:
        rates: Output of `pair_coalescence_rate` with the columns `(a, a)`,
            `(b, b)` and `(a, b)` (or `(b, a)`).
        pair: The pair `(a, b)` of sample set keys, with `a` and `b`
            different.

    Returns:
        Series indexed like `rates`. A bin where the rate within the sets
        is zero, infinite or not defined is NaN.

    Raises:
        ValueError: If `rates` lacks a column that is needed, or the two
            keys are the same.

    Examples:
        >>> rates = pd.DataFrame(
        ...     {
        ...         ("a", "a"): [2.0, 4.0],
        ...         ("b", "b"): [4.0, 4.0],
        ...         ("a", "b"): [3.0, 1.0],
        ...     },
        ... )
        >>> relative_cross_rate(rates, ("a", "b")).tolist()
        [1.0, 0.25]
    """
    first, second = pair
    if first == second:
        raise ValueError("A cross rate needs two different sample sets")
    columns = set(rates.columns)
    between = pair if pair in columns else (second, first)
    needed = [between, (first, first), (second, second)]
    missing = [column for column in needed if column not in columns]
    if missing:
        raise ValueError(f"The rates have no column {missing[0]!r}")
    within = (rates[(first, first)] + rates[(second, second)]) / 2
    within = within.where(np.isfinite(within))
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = rates[between] / within
    return relative.where(np.isfinite(relative))
