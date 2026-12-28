"""Computations on tree sequences.

Plain functions that take `tskit` objects and return DataFrames. They do no
plotting, hold no state and know nothing about Panel or the datastore.
"""

from .annotations import assign_lanes, read_annotations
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
from .pca import TimePCA, sample_pca, time_pca, time_slices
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
    "ONEWAY_STATS",
    "PAIRWISE_STATS",
    "Clustering",
    "TimePCA",
    "add_default_individuals_and_population",
    "assign_lanes",
    "cluster_matrix",
    "curve_labels",
    "density",
    "edge_coverage",
    "edge_table",
    "edge_time_breaks",
    "edge_time_histogram",
    "fst_matrix",
    "gnn_haplotypes",
    "gnn_mean",
    "gnn_samples",
    "individual_populations",
    "lonlat_to_mercator",
    "mercator_extent",
    "node_css",
    "outlier_windows",
    "pair_coalescence_rate",
    "read_annotations",
    "relative_cross_rate",
    "sample_nodes",
    "sample_pca",
    "sample_set_pairs",
    "silverman_bandwidth",
    "time_breaks",
    "time_pca",
    "time_slices",
    "tree_index_at",
    "tree_indices",
    "violin_outlines",
    "window_breakpoints",
    "window_densities",
    "windowed_pairwise_stat",
    "windowed_stat",
    "windows_from_size",
    "zscore",
]
