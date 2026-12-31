"""Density estimates of the window values of a statistic."""

from collections.abc import Hashable, Mapping, Sequence
from typing import Literal

import numpy as np
import pandas as pd
import tskit

from .accessibility import Intervals, check_accessible, mask_inaccessible
from .stats import Mode, windowed_stat, windows_from_size, zscore

CHUNK = 16
"""Number of grid points evaluated at a time, to bound the memory used."""


def silverman_bandwidth(values: np.ndarray) -> float:
    """Return Silverman's rule-of-thumb bandwidth of a sample.

    Args:
        values: Finite values; at least two, not all equal.

    Returns:
        `0.9 * min(sd, iqr / 1.34) * n ** (-1 / 5)`, with the standard
        deviation alone if the interquartile range is zero.

    Examples:
        >>> round(silverman_bandwidth(np.arange(100.0)), 2)
        10.39
    """
    spread = values.std(ddof=1)
    q75, q25 = np.percentile(values, [75, 25])
    robust = (q75 - q25) / 1.34
    scale = min(spread, robust) if robust > 0 else spread
    return float(0.9 * scale * values.size ** (-0.2))


def density(
    values, points: int = 200, cut: float = 3.0, bandwidth: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the density of a sample with a Gaussian kernel.

    Args:
        values: The sample. Values that are not finite (NaN, infinite) are
            left out.
        points: Number of points of the grid to evaluate the density at.
        cut: How far the grid goes beyond the smallest and the largest value,
            in bandwidths. Use 0 to stay within the data (as for a violin).
        bandwidth: Width of the kernel; by default Silverman's rule
            (`silverman_bandwidth`).

    Returns:
        The grid `x` and the density `y` at its points, which integrates
        to 1 (over the whole line; a little less if `cut` is small). Both
        are empty if fewer than two finite values are given, or if all are
        equal, as no density can be estimated then.

    Raises:
        ValueError: If `points` is less than 2, `cut` is negative or the
            bandwidth is not positive.

    Examples:
        >>> x, y = density([1.0, 2.0, 2.0, 3.0], points=5, cut=0)
        >>> x.tolist()
        [1.0, 1.5, 2.0, 2.5, 3.0]
        >>> bool(y[2] > y[0])
        True
        >>> density([5.0, 5.0])[0].size
        0
    """
    if points < 2:
        raise ValueError("The density needs at least two points")
    if cut < 0:
        raise ValueError("`cut` cannot be negative")
    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    empty = np.empty(0), np.empty(0)
    if sample.size < 2 or np.ptp(sample) == 0:
        return empty
    width = silverman_bandwidth(sample) if bandwidth is None else bandwidth
    if not np.isfinite(width) or width <= 0:
        raise ValueError("The bandwidth must be positive and finite")
    grid = np.linspace(
        sample.min() - cut * width, sample.max() + cut * width, points
    )
    heights = np.empty(points)
    norm = sample.size * width * np.sqrt(2 * np.pi)
    for start in range(0, points, CHUNK):
        part = grid[start : start + CHUNK]
        scaled = (part[:, None] - sample[None, :]) / width
        heights[start : start + CHUNK] = np.exp(-0.5 * scaled**2).sum(1) / norm
    return grid, heights


def violin_outlines(data: pd.DataFrame, points: int = 100) -> pd.DataFrame:
    """Return the outline of a violin for each column of a table.

    Args:
        data: One column per series (for example a sample set); the values
            of the rows are its distribution.
        points: Number of points of each outline.

    Returns:
        Table with one row per outline point and the columns `series` (the
        column label), `value` (position on the value axis, from the
        smallest to the largest value of the series) and `width` (the
        density, scaled to 1 at the highest point of its own series). A
        series without a density (fewer than two different finite values)
        has no rows.

    Examples:
        >>> table = pd.DataFrame({"a": [1.0, 2.0, 2.0, 3.0], "b": [4.0] * 4})
        >>> outline = violin_outlines(table, points=5)
        >>> outline["series"].unique().tolist()
        ['a']
        >>> float(outline["width"].max())
        1.0
    """
    parts = []
    for name in data.columns:
        grid, heights = density(data[name], points=points, cut=0)
        if grid.size == 0:
            continue
        parts.append(
            pd.DataFrame(
                {
                    "series": [name] * grid.size,
                    "value": grid,
                    "width": heights / heights.max(),
                }
            )
        )
    if not parts:
        return pd.DataFrame({"series": [], "value": [], "width": []})
    return pd.concat(parts, ignore_index=True)


def window_densities(
    ts: tskit.TreeSequence,
    sample_sets: Mapping[Hashable, Sequence[int]],
    stat: Literal["diversity", "Tajimas_D"] = "diversity",
    modes: Sequence[Mode] = ("site",),
    window_sizes: Sequence[int] = (10_000,),
    z_transform: bool = False,
    points: int = 200,
    accessible: Intervals | None = None,
    masked: bool = False,
) -> pd.DataFrame:
    """Estimate the density of a statistic's window values, per facet.

    For every combination of mode and window size the statistic is
    computed in windows of that size (see `windowed_stat`), and the density
    of the window values is estimated for each sample set.

    With `accessible`, the window values are those of the accessible part of
    the genome (see `windowed_stat`): a window without accessible sequence
    has no value and is left out of the density. The tree sequence is
    masked once, not once for each mode and window size.

    Args:
        ts: Tree sequence to analyse.
        sample_sets: Mapping from a label to the sample node ids of the
            set. Sets must be non-empty.
        stat: Name of the statistic; one of `ONEWAY_STATS`.
        modes: Modes to compute the statistic in, `"site"` and/or
            `"branch"`. Branch mode requires calibrated trees.
        window_sizes: Window sizes, in sequence coordinates (see
            `windows_from_size`).
        z_transform: Express the window values of each sample set as Z
            scores (see `zscore`) before the density is estimated.
        points: Number of points of each density curve.
        accessible: Accessible intervals, as for `check_accessible`, or
            `None` to use all of the sequence.
        masked: Say that `ts` is already the result of `mask_inaccessible`
            with `accessible`, so that it is not masked again.

    Returns:
        Table with one row per point of a density curve and the columns
        `mode`, `window_size`, `set` (the label of the sample set), `x`
        (the value of the statistic) and `y` (the density). Rows are in
        the order of `modes`, `window_sizes` and `sample_sets`. A sample
        set whose window values have no density (fewer than two different
        finite values) has no rows in that combination.

    Raises:
        ValueError: If `stat` is unsupported, there are no sample sets or
            a set is empty, a window size is not positive, or the
            accessible intervals are not valid for `ts`.

    Examples:
        The window values of a tree sequence with a single tree are all
        equal, so there is no density to estimate:

        >>> ts = tskit.Tree.generate_balanced(8, span=100).tree_sequence
        >>> table = window_densities(
        ...     ts, {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}, window_sizes=[10]
        ... )
        >>> table.columns.tolist()
        ['mode', 'window_size', 'set', 'x', 'y']
        >>> table.empty
        True
    """
    columns = ["mode", "window_size", "set", "x", "y"]
    parts = []
    if accessible is not None:
        accessible = check_accessible(ts, accessible)
        if not masked:
            ts = mask_inaccessible(ts, accessible)
    for mode in modes:
        for size in window_sizes:
            values = windowed_stat(
                ts,
                sample_sets,
                stat=stat,
                windows=windows_from_size(ts, size),
                mode=mode,
                accessible=accessible,
                masked=True,
            )
            if z_transform:
                values = zscore(values)
            for label in values.columns:
                grid, heights = density(values[label], points=points)
                if grid.size == 0:
                    continue
                parts.append(
                    pd.DataFrame(
                        {
                            "mode": mode,
                            "window_size": size,
                            "set": [label] * grid.size,
                            "x": grid,
                            "y": heights,
                        }
                    )
                )
    if not parts:
        return pd.DataFrame({name: [] for name in columns})
    return pd.concat(parts, ignore_index=True)[columns]
