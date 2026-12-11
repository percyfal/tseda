"""Plotting widgets.

Widgets take plain inputs (DataFrames, arrays, colour maps) as `param`
parameters and draw them. They do not import the datastore.
"""

from .curves import WindowedCurves
from .heatmap import Heatmap
from .stacked_area import StackedArea
from .stacked_bar import StackedBar

__all__ = ["Heatmap", "StackedArea", "StackedBar", "WindowedCurves"]
