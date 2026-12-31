"""Computations on tree sequences.

Plain functions that take `tskit` objects and return DataFrames. They do no
plotting, hold no state and know nothing about Panel or the datastore.
"""

from .accessibility import (
    accessible_lengths,
    check_accessible,
    check_intervals,
    inaccessible_intervals,
    mask_inaccessible,
    read_accessible,
)
from .accessible_summary import accessibility_summary
from .annotations import assign_lanes, read_annotations
from .balance import (
    BALANCE_STATS,
    balance_tables,
    defined_fractions,
    tree_balance,
    window_means,
    windowed_balance,
)
from .cluster import Clustering, cluster_matrix
from .coalescence import (
    pair_coalescence_rate,
    relative_cross_rate,
    time_breaks,
)
from .defaults import add_default_individuals_and_population
from .density import (
    density,
    silverman_bandwidth,
    violin_outlines,
    window_densities,
)
from .edges import (
    edge_coverage,
    edge_table,
    edge_time_breaks,
    edge_time_histogram,
)
from .geo import lonlat_to_mercator, mercator_extent
from .individuals import individual_populations
from .pca import sample_pca
from .stats import (
    ONEWAY_STATS,
    PAIRWISE_STATS,
    curve_labels,
    outlier_windows,
    sample_set_pairs,
    window_breakpoints,
    windowed_pairwise_stat,
    windowed_stat,
    windows_from_size,
    zscore,
)
from .structure import fst_matrix, gnn_haplotypes, gnn_mean, gnn_samples
from .trees import node_css, sample_nodes, tree_index_at, tree_indices

__all__ = [
    "BALANCE_STATS",
    "ONEWAY_STATS",
    "PAIRWISE_STATS",
    "Clustering",
    "accessibility_summary",
    "accessible_lengths",
    "add_default_individuals_and_population",
    "assign_lanes",
    "balance_tables",
    "check_accessible",
    "check_intervals",
    "cluster_matrix",
    "curve_labels",
    "defined_fractions",
    "density",
    "edge_coverage",
    "edge_table",
    "edge_time_breaks",
    "edge_time_histogram",
    "fst_matrix",
    "gnn_haplotypes",
    "gnn_mean",
    "gnn_samples",
    "inaccessible_intervals",
    "individual_populations",
    "lonlat_to_mercator",
    "mask_inaccessible",
    "mercator_extent",
    "node_css",
    "outlier_windows",
    "pair_coalescence_rate",
    "read_accessible",
    "read_annotations",
    "relative_cross_rate",
    "sample_nodes",
    "sample_pca",
    "sample_set_pairs",
    "silverman_bandwidth",
    "time_breaks",
    "tree_balance",
    "tree_index_at",
    "tree_indices",
    "violin_outlines",
    "window_breakpoints",
    "window_densities",
    "window_means",
    "windowed_balance",
    "windowed_pairwise_stat",
    "windowed_stat",
    "windows_from_size",
    "zscore",
]
