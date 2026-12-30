"""How much of a genome, and how many sites, are accessible."""

import numpy as np
import pandas as pd
import tskit

from .accessibility import Intervals, accessible_lengths, check_accessible
from .stats import Windows, window_breakpoints


def accessibility_summary(
    ts: tskit.TreeSequence,
    accessible: Intervals,
    windows: Windows = None,
) -> pd.DataFrame:
    """Count the accessible bases and sites of each window.

    Args:
        ts: Tree sequence to describe. Its sites are counted as they are,
            so give the tree sequence before it is masked.
        accessible: Accessible intervals, as for `check_accessible`.
        windows: Number of equal-width windows, explicit breakpoints, or
            `None` for one window spanning the sequence (the whole
            contig).

    Returns:
        Data frame with one row per window, indexed by window start, and
        the columns `length` (of the window), `accessible_length` and
        `accessible_fraction` (in base pairs, and their ratio), and `sites`
        and `accessible_sites` (the sites of the tree sequence in the
        window, and those of them in an accessible interval).

    Raises:
        ValueError: If the intervals or the windows are not valid.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4, span=10).tree_sequence
        >>> tables = ts.dump_tables()
        >>> for position in (1, 6, 8):
        ...     _ = tables.sites.add_row(position, "0")
        >>> ts = tables.tree_sequence()
        >>> table = accessibility_summary(ts, [(0, 5), (8, 10)], windows=2)
        >>> table[["accessible_length", "sites", "accessible_sites"]]
             accessible_length  sites  accessible_sites
        0.0                5.0      1                 1
        5.0                2.0      2                 1
    """
    merged = check_accessible(ts, accessible)
    breakpoints = window_breakpoints(ts, windows)
    length = np.diff(breakpoints)
    reached = accessible_lengths(merged, breakpoints)
    positions = ts.sites_position
    place = np.searchsorted(breakpoints, positions, side="right") - 1
    before = np.searchsorted(merged[:, 0], positions, side="right") - 1
    inside = (before >= 0) & (positions < merged[:, 1][before])
    size = len(length)
    return pd.DataFrame(
        {
            "length": length,
            "accessible_length": reached,
            "accessible_fraction": reached / length,
            "sites": np.bincount(place, minlength=size),
            "accessible_sites": np.bincount(place[inside], minlength=size),
        },
        index=breakpoints[:-1],
    )
