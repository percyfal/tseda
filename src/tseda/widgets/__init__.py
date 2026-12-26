"""Plotting widgets.

Widgets take plain inputs (DataFrames, arrays, colour maps) as `param`
parameters and draw them. They do not import the datastore.
"""

from ._helpers import LEGEND_POSITIONS
from ._options import (
    HasBorders,
    HasColorbarPosition,
    HasHeight,
    HasLegendPosition,
    HasTitle,
    HasXRange,
)
from .annotation_track import AnnotationTrack
from .binned_heatmap import BinnedHeatmap
from .boxplot import WindowedBoxplots
from .curves import WindowedCurves
from .density_grid import DensityGrid
from .edge_segments import EdgeSegments
from .heatmap import Heatmap
from .sample_map import SampleMap
from .scatter import Scatter
from .stacked_area import StackedArea
from .stacked_bar import StackedBar
from .tree_view import TreeView

__all__ = [
    "LEGEND_POSITIONS",
    "AnnotationTrack",
    "BinnedHeatmap",
    "DensityGrid",
    "EdgeSegments",
    "HasBorders",
    "HasColorbarPosition",
    "HasHeight",
    "HasLegendPosition",
    "HasTitle",
    "HasXRange",
    "Heatmap",
    "SampleMap",
    "Scatter",
    "StackedArea",
    "StackedBar",
    "TreeView",
    "WindowedBoxplots",
    "WindowedCurves",
]
