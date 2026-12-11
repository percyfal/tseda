"""Computations on tree sequences.

Plain functions that take `tskit` objects and return DataFrames. They do no
plotting, hold no state and know nothing about Panel or the datastore.
"""

from .geo import lonlat_to_mercator
from .stats import (
    ONEWAY_STATS,
    PAIRWISE_STATS,
    window_breakpoints,
    windowed_pairwise_stat,
    windowed_stat,
    windows_from_size,
)
from .structure import fst_matrix, gnn_haplotypes, gnn_mean, gnn_samples

__all__ = [
    "ONEWAY_STATS",
    "PAIRWISE_STATS",
    "fst_matrix",
    "gnn_haplotypes",
    "gnn_mean",
    "gnn_samples",
    "lonlat_to_mercator",
    "window_breakpoints",
    "windowed_pairwise_stat",
    "windowed_stat",
    "windows_from_size",
]
