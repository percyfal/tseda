"""Plots of a tree sequence, with their own controls.

A plot takes a `tskit.TreeSequence` and plain inputs (sample sets, names,
colours), calls `tseda.compute` and composes `tseda.widgets`. Its options
are `param` parameters and `controls` shows them as widgets, so the same
plot works in a notebook and in the application. Plots do not import the
datastore, the selection or the pages.
"""

from .density import DensityPlot
from .gnn import GNNBarPlot, GNNHaplotypePlot
from .map import MapPlot
from .pca import PCAPlot
from .stats import MultiwayStatsPlot, OnewayStatsPlot
from .structure import FstPlot, GNNClusterPlot
from .trees import TreePlot

__all__ = [
    "DensityPlot",
    "FstPlot",
    "GNNBarPlot",
    "GNNClusterPlot",
    "GNNHaplotypePlot",
    "MapPlot",
    "MultiwayStatsPlot",
    "OnewayStatsPlot",
    "PCAPlot",
    "TreePlot",
]
