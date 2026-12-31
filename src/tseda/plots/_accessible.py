"""Restrict a plot to the accessible part of the genome."""

import numpy as np
import param
import tskit

from tseda.compute import (
    accessibility_summary,
    check_accessible,
    mask_inaccessible,
)

PER_BASE_STATS = ("diversity", "divergence")
"""Statistics that are divided by the accessible length of a window."""


class HasAccessible(param.Parameterized):
    """Let a plot use only the accessible part of the genome.

    The plot has the parameter `accessible`, a table of the accessible
    regions. A plot that uses this class must have the parameters `ts` and
    `statistic`, ask `_merged_accessible` for the checked intervals when it
    computes, give `_masked_ts` of them to the computation (with the
    intervals and `masked=True`, so that it does not mask again) and add
    `_accessible_text` to its caption. `accessible` is added to the
    parameters that the plot watches.
    """

    _watched = ("accessible",)

    _masked_cache = None
    """The tree sequence, the intervals and the masked tree sequence."""

    _NO_VALUE_TEXT = "A window without accessible sequence has no value."
    """The last sentence of the note in the caption."""

    accessible = param.DataFrame(
        default=None,
        doc=(
            "The accessible part of the genome: a table with the columns "
            "`start` and `end` (base pairs, like tskit positions), for "
            "example from `tseda.compute.read_accessible`. Sites and trees "
            "in the rest are left out. Diversity and divergence are then "
            "per accessible base pair in each window; the other "
            "statistics are ratios or means over what is accessible. A "
            "window without accessible sequence has no value. By default "
            "all of the sequence is used. The table is checked when the "
            "plot is drawn: one that is empty, has an interval that does "
            "not end after it starts or lies outside the sequence raises "
            "`ValueError`. Assign a new table; changing one in place does "
            "not redraw."
        ),
    )

    def _merged_accessible(self) -> np.ndarray | None:
        """Return the checked accessible intervals, or `None` if all count.

        Raises:
            ValueError: If the intervals are not valid for the sequence.
        """
        if self.accessible is None or self.ts is None:
            return None
        return check_accessible(self.ts, self.accessible)

    def _masked_ts(self, merged: np.ndarray | None) -> tskit.TreeSequence:
        """Return the tree sequence without its inaccessible part.

        It is made once for the same tree sequence and intervals, so a
        change of any other option does not mask again.
        """
        if merged is None:
            return self.ts
        cached = self._masked_cache
        if (
            cached is None
            or cached[0] is not self.ts
            or not np.array_equal(cached[1], merged)
        ):
            masked = mask_inaccessible(self.ts, merged)
            self._masked_cache = (self.ts, merged, masked)
        return self._masked_cache[2]

    def _accessible_text(self) -> str:
        """Say that the inaccessible part is left out, and how much it is."""
        merged = self._merged_accessible()
        if merged is None:
            return ""
        total = accessibility_summary(self.ts, merged).iloc[0]
        text = (
            "Only the accessible part of the sequence is used: sites and "
            "trees in the rest are left out"
        )
        if self.statistic in PER_BASE_STATS:
            text += (
                ", and the values are per accessible base pair of each window"
            )
        text += (
            f". {100 * total.accessible_fraction:.0f}% of the sequence "
            f"({total.accessible_length:,.0f} of {total.length:,.0f} base "
            "pairs) is accessible"
        )
        if total.sites > 0:
            text += (
                f", and {total.accessible_sites:,.0f} of {total.sites:,.0f} "
                "sites"
            )
        return f"{text}. {self._NO_VALUE_TEXT}"
