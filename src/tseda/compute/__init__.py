"""Computations on tree sequences.

Plain functions that take `tskit` objects and return DataFrames. They do no
plotting, hold no state and know nothing about Panel or the datastore.
"""

from .stats import (
    ONEWAY_STATS,
    PAIRWISE_STATS,
    window_breakpoints,
    windowed_pairwise_stat,
    windowed_stat,
)

__all__ = [
    "ONEWAY_STATS",
    "PAIRWISE_STATS",
    "window_breakpoints",
    "windowed_pairwise_stat",
    "windowed_stat",
]
