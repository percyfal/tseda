"""Windowed population genetic statistics."""

import collections
import itertools
import math
from collections.abc import Hashable, Mapping, Sequence
from numbers import Integral
from typing import Literal

import numpy as np
import pandas as pd
import tskit

from ._checks import check_sample_sets
from ._labels import key_index
from .accessibility import (
    Intervals,
    accessible_lengths,
    check_accessible,
    mask_inaccessible,
)

ONEWAY_STATS = ("diversity", "Tajimas_D")
PAIRWISE_STATS = ("Fst", "divergence")

Windows = int | Sequence[float] | np.ndarray | None
Mode = Literal["site", "branch"]


def window_breakpoints(ts: tskit.TreeSequence, windows: Windows) -> np.ndarray:
    """Convert a window specification to window breakpoints.

    Args:
        ts: Tree sequence the windows refer to.
        windows: Number of equal-width windows, explicit breakpoints (start
            at 0 and end at the sequence length), or `None` for one window
            spanning the whole sequence.

    Returns:
        Increasing array of `n + 1` breakpoints for `n` windows.

    Raises:
        ValueError: If the number of windows is less than one, or the
            breakpoints are not valid for `ts`.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> window_breakpoints(ts, 2).tolist()
        [0.0, 0.5, 1.0]
        >>> window_breakpoints(ts, None).tolist()
        [0.0, 1.0]
    """
    if isinstance(windows, Integral):
        if windows < 1:
            raise ValueError("Number of windows must be at least 1")
        return np.linspace(0, ts.sequence_length, int(windows) + 1)
    breakpoints = ts.parse_windows(windows)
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


def windows_from_size(
    ts: tskit.TreeSequence, window_size: float
) -> np.ndarray:
    """Convert a window size to window breakpoints.

    The sequence is divided into `int(sequence_length / window_size)`
    equal-width windows, so the windows are only as wide as `window_size`
    when it divides the sequence length. A size at least as large as the
    sequence gives one window spanning it.

    Args:
        ts: Tree sequence the windows refer to.
        window_size: Approximate window width in sequence coordinates;
            must be finite and positive.

    Returns:
        Increasing array of `n + 1` breakpoints for `n >= 1` windows.

    Raises:
        ValueError: If `window_size` is not finite and positive.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4, span=100).tree_sequence
        >>> windows_from_size(ts, 25).tolist()
        [0.0, 25.0, 50.0, 75.0, 100.0]
        >>> windows_from_size(ts, 1000).tolist()
        [0.0, 100.0]
    """
    if not math.isfinite(window_size) or window_size <= 0:
        raise ValueError(
            f"Window size must be finite and positive, got {window_size}"
        )
    count = max(1, int(ts.sequence_length / window_size))
    return window_breakpoints(ts, count)


def sample_set_pairs(
    names: Mapping[int, str],
) -> dict[str, tuple[int, int]]:
    """Name every pair of sample sets for a list of choices.

    The label is what a person reads, the value is the pair of ids, so the
    ids never have to be parsed back from the label.

    Args:
        names: Mapping from sample set id to name, in the order the sets
            are listed.

    Returns:
        Mapping from label to the pair of ids, for every combination of two
        sets in the order of `names`. The label is "<name> & <name>". Names
        are unique in the app, but a name may contain " & ", so the labels
        of two pairs can be equal; those labels get the ids added, as
        "<name> & <name> (<id>, <id>)". The ids are added again if that
        label is taken too, so no pair is lost and a label that is not
        shared is never changed.

    Examples:
        >>> sample_set_pairs({1: "CHB", 4: "YRI", 7: "CEU"})
        {'CHB & YRI': (1, 4), 'CHB & CEU': (1, 7), 'YRI & CEU': (4, 7)}
        >>> sample_set_pairs({0: "a & b", 1: "c", 2: "a", 3: "b & c"})[
        ...     "a & b & c (0, 1)"
        ... ]
        (0, 1)
    """
    pairs = {
        (first, second): f"{names[first]} & {names[second]}"
        for first, second in itertools.combinations(names, 2)
    }
    counts = collections.Counter(pairs.values())
    taken = {label for label, count in counts.items() if count == 1}
    choices = {}
    for (first, second), label in pairs.items():
        if counts[label] > 1:
            suffix = f" ({first}, {second})"
            label += suffix
            while label in taken:
                label += suffix
            taken.add(label)
        choices[label] = (first, second)
    return choices


def curve_labels(
    names: Mapping[Hashable, str],
    pairs: Sequence[tuple[Hashable, Hashable]],
) -> dict[tuple[Hashable, Hashable], str]:
    """Label the curves of sample sets and of pairs of sample sets.

    A set `(a, a)` is labelled by its name and a pair `(a, b)` by
    "<name> & <name>". A name may contain " & ", so two curves can get the
    same label (a set named "A & B" next to sets "A" and "B"). Those
    labels get the keys added, as "<label> (<key>)" for a set and
    "<label> (<key>, <key>)" for a pair, and again if that label is taken
    too, so that every curve keeps a label of its own and a label that is
    not shared is never changed. Choosing names that read well is up to
    the user.

    Args:
        names: Mapping from sample set key to name.
        pairs: The curves, as pairs of keys; `(a, a)` for the sample set
            `a` itself.

    Returns:
        Mapping from each pair to its label, in the order of `pairs`.

    Examples:
        >>> names = {0: "A", 1: "B", 2: "A & B"}
        >>> curve_labels(names, [(0, 0), (2, 2), (0, 1)])
        {(0, 0): 'A', (2, 2): 'A & B (2)', (0, 1): 'A & B (0, 1)'}
    """
    plain = {
        (first, second): (
            names[first]
            if first == second
            else f"{names[first]} & {names[second]}"
        )
        for first, second in pairs
    }
    counts = collections.Counter(plain.values())
    taken = {label for label, count in counts.items() if count == 1}
    labels = {}
    for (first, second), label in plain.items():
        if counts[label] > 1:
            keys = str(first) if first == second else f"{first}, {second}"
            label += f" ({keys})"
            while label in taken:
                label += f" ({keys})"
            taken.add(label)
        labels[(first, second)] = label
    return labels


def _as_table(values, breakpoints: np.ndarray) -> np.ndarray:
    """Make tskit output two-dimensional: one row per window."""
    return np.asarray(values).reshape(len(breakpoints) - 1, -1)


def _masked(
    ts: tskit.TreeSequence,
    accessible: Intervals,
    masked: bool,
    breakpoints: np.ndarray,
) -> tuple[tskit.TreeSequence, np.ndarray]:
    """Return the tree sequence to compute on and the accessible lengths."""
    merged = check_accessible(ts, accessible)
    lengths = accessible_lengths(merged, breakpoints)
    return (ts if masked else mask_inaccessible(ts, merged)), lengths


def _per_accessible_length(
    table: np.ndarray, lengths: np.ndarray, divide: bool
) -> np.ndarray:
    """Divide counts by the accessible length; a window without any is NaN.

    Statistics that are ratios (Tajima's D, Fst) are not divided.
    """
    table = np.array(table, dtype=float)
    if divide:
        with np.errstate(divide="ignore", invalid="ignore"):
            table = table / lengths[:, None]
    table[lengths == 0] = np.nan
    return table


def windowed_stat(
    ts: tskit.TreeSequence,
    sample_sets: Mapping[Hashable, Sequence[int]],
    stat: Literal["diversity", "Tajimas_D"] = "diversity",
    windows: Windows = None,
    mode: Mode = "site",
    accessible: Intervals | None = None,
    masked: bool = False,
) -> pd.DataFrame:
    """Compute a one-way statistic per sample set in genomic windows.

    Thin wrapper around the `tskit.TreeSequence` method named by `stat`.
    With `accessible` only the accessible part of the sequence is used: see
    `tseda.compute.mask_inaccessible`. The diversity is then the count per
    accessible base pair, and a window without accessible sequence is
    `NaN`. Tajima's D is not a count per base pair, so it only leaves out
    what is not accessible.

    Args:
        ts: Tree sequence to analyse.
        sample_sets: Mapping from a label (e.g. a sample set id or name) to
            the sample node ids in that set. Sets must be non-empty.
        stat: Name of the statistic; one of `ONEWAY_STATS`.
        windows: Number of equal-width windows, explicit breakpoints, or
            `None` for one window spanning the sequence.
        mode: Whether to compute the statistic on `"site"` or `"branch"`
            data. Branch mode requires calibrated trees.
        accessible: Accessible intervals, as for
            `tseda.compute.check_accessible`, or `None` to use all of the
            sequence.
        masked: Say that `ts` is already the result of
            `tseda.compute.mask_inaccessible` for `accessible`, which saves
            masking it again when the statistic is computed repeatedly.
            Not used without `accessible`.

    Returns:
        Data frame with one row per window, indexed by window start, and
        one column per sample set labelled by the keys of `sample_sets`.

    Raises:
        ValueError: If `stat` is not supported, there are no sample sets,
            a sample set is empty, or `accessible` is not valid.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> df = windowed_stat(
        ...     ts, {"a": [0, 1], "b": [2, 3]}, windows=2, mode="branch"
        ... )
        >>> df.shape
        (2, 2)
        >>> df.index.tolist()
        [0.0, 0.5]
    """
    if stat not in ONEWAY_STATS:
        raise ValueError(f"Unsupported statistic {stat!r}; use {ONEWAY_STATS}")
    check_sample_sets(sample_sets)
    breakpoints = window_breakpoints(ts, windows)
    options: dict = {}
    if accessible is not None:
        ts, lengths = _masked(ts, accessible, masked, breakpoints)
        if stat == "diversity":
            options["span_normalise"] = False
    values = getattr(ts, stat)(
        [list(samples) for samples in sample_sets.values()],
        windows=breakpoints,
        mode=mode,
        **options,
    )
    table = _as_table(values, breakpoints)
    if accessible is not None:
        table = _per_accessible_length(table, lengths, stat == "diversity")
    return pd.DataFrame(
        table, index=breakpoints[:-1], columns=key_index(sample_sets)
    )


def windowed_pairwise_stat(
    ts: tskit.TreeSequence,
    sample_sets: Mapping[Hashable, Sequence[int]],
    pairs: Sequence[tuple[Hashable, Hashable]],
    stat: Literal["Fst", "divergence"] = "Fst",
    windows: Windows = None,
    mode: Mode = "site",
    accessible: Intervals | None = None,
    masked: bool = False,
) -> pd.DataFrame:
    """Compute a two-way statistic for pairs of sample sets in windows.

    Thin wrapper around the `tskit.TreeSequence` method named by `stat`.
    With `accessible` only the accessible part of the sequence is used: see
    `tseda.compute.mask_inaccessible`. The divergence is then the count per
    accessible base pair, and a window without accessible sequence is
    `NaN`. Fst is not a count per base pair, so it only leaves out what is
    not accessible.

    Args:
        ts: Tree sequence to analyse.
        sample_sets: Mapping from a label to the sample node ids in that
            set. Sets must be non-empty.
        pairs: Pairs of keys of `sample_sets` to compare.
        stat: Name of the statistic; one of `PAIRWISE_STATS`.
        windows: Number of equal-width windows, explicit breakpoints, or
            `None` for one window spanning the sequence.
        mode: Whether to compute the statistic on `"site"` or `"branch"`
            data. Branch mode requires calibrated trees.
        accessible: Accessible intervals, as for
            `tseda.compute.check_accessible`, or `None` to use all of the
            sequence.
        masked: Say that `ts` is already the result of
            `tseda.compute.mask_inaccessible` for `accessible`, which saves
            masking it again when the statistic is computed repeatedly.
            Not used without `accessible`.

    Returns:
        Data frame with one row per window, indexed by window start, and
        one column per pair, labelled by the `(a, b)` tuple from `pairs`.

    Raises:
        ValueError: If `stat` is not supported, a sample set is empty,
            `pairs` is empty, a pair refers to an unknown sample set, or
            `accessible` is not valid.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> df = windowed_pairwise_stat(
        ...     ts,
        ...     {"a": [0, 1], "b": [2, 3]},
        ...     [("a", "b")],
        ...     stat="divergence",
        ...     windows=2,
        ...     mode="branch",
        ... )
        >>> df.shape
        (2, 1)
        >>> df.columns.tolist()
        [('a', 'b')]
    """
    if stat not in PAIRWISE_STATS:
        raise ValueError(
            f"Unsupported statistic {stat!r}; use {PAIRWISE_STATS}"
        )
    check_sample_sets(sample_sets)
    if len(pairs) == 0:
        raise ValueError("At least one pair is required")
    position = {key: i for i, key in enumerate(sample_sets)}
    try:
        indexes = [(position[a], position[b]) for a, b in pairs]
    except KeyError as error:
        raise ValueError(f"Unknown sample set {error.args[0]!r}") from error
    breakpoints = window_breakpoints(ts, windows)
    options: dict = {}
    if accessible is not None:
        ts, lengths = _masked(ts, accessible, masked, breakpoints)
        if stat == "divergence":
            options["span_normalise"] = False
    values = getattr(ts, stat)(
        [list(samples) for samples in sample_sets.values()],
        indexes=indexes,
        windows=breakpoints,
        mode=mode,
        **options,
    )
    table = _as_table(values, breakpoints)
    if accessible is not None:
        table = _per_accessible_length(table, lengths, stat == "divergence")
    return pd.DataFrame(
        table,
        index=breakpoints[:-1],
        columns=pd.Index(list(pairs), tupleize_cols=False),
    )


def outlier_windows(data: pd.DataFrame, tail: float = 0.025) -> pd.DataFrame:
    """Find the windows whose value is extreme within their own series.

    A window is an outlier if its value is below the `tail` quantile or
    above the `1 - tail` quantile of the finite values of its column,
    i.e. of that series along the whole genome. This is an empirical
    description of the distribution only: it is not a significance test and
    uses no null model or correction for testing many windows.

    Args:
        data: Statistic values; one row per window, one column per series.
        tail: Fraction of the values in each tail, between 0 and 0.5
            (exclusive).

    Returns:
        Boolean data frame with the index and columns of `data`; `True`
        marks an outlier window. Missing and infinite values are never
        outliers, and a column without finite values has none.

    Raises:
        ValueError: If `tail` is not between 0 and 0.5 (exclusive).

    Examples:
        >>> df = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0, 100.0]})
        >>> outlier_windows(df, tail=0.1)["a"].tolist()
        [True, False, False, False, True]
    """
    if not 0 < tail < 0.5:
        raise ValueError(f"tail must be between 0 and 0.5, got {tail!r}")
    values = data.to_numpy(dtype=float)
    marked = np.zeros(values.shape, dtype=bool)
    for column in range(values.shape[1]):
        finite = np.isfinite(values[:, column])
        if not finite.any():
            continue
        low, high = np.quantile(values[finite, column], [tail, 1 - tail])
        marked[finite, column] = (values[finite, column] < low) | (
            values[finite, column] > high
        )
    return pd.DataFrame(marked, index=data.index, columns=data.columns)


def zscore(data: pd.DataFrame) -> pd.DataFrame:
    """Express each column as a Z score of its own values.

    Each value has the mean of its column subtracted and is divided by the
    standard deviation of the column (the population standard deviation, so
    `ddof=0`). Only the finite values of a column count towards the mean
    and the deviation. A value of 3 is three standard deviations above the
    mean of its own curve, which makes curves of different scales comparable.

    Args:
        data: Statistic values; one row per window, one column per series.

    Returns:
        Data frame with the index and columns of `data`. Missing and
        infinite values become NaN. A column with no finite values, or whose
        finite values are all equal (no deviation), is all NaN.

    Examples:
        >>> df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [5.0, 5.0, 5.0]})
        >>> expected = [-1.2247, 0.0, 1.2247]
        >>> bool(np.allclose(zscore(df)["a"], expected, atol=1e-4))
        True
        >>> bool(zscore(df)["b"].isna().all())
        True
    """
    values = data.to_numpy(dtype=float)
    result = np.full(values.shape, np.nan)
    for column in range(values.shape[1]):
        finite = np.isfinite(values[:, column])
        if not finite.any():
            continue
        series = values[finite, column]
        if np.all(series == series[0]):
            continue  # no deviation; rounding must not invent one
        # Scale to at most 1 in size, so that nothing can overflow, by a power
        # of two, which is exact (dividing by the maximum rounds values that
        # are a few steps apart). Then move the smallest value to 0 (exact
        # for values that are close, whose difference a mean near 1 would
        # round away) and scale to 1 again.
        _, exponent = np.frexp(np.abs(series).max())
        series = np.ldexp(series, -exponent)
        series = series - series.min()
        top = series.max()
        if top == 0:
            continue
        series = series / top
        deviation = series.std()
        if deviation == 0:
            continue
        result[finite, column] = (series - series.mean()) / deviation
    return pd.DataFrame(result, index=data.index, columns=data.columns)
