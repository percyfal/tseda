"""Plotting widgets.

Widgets take plain inputs (DataFrames, arrays, colour maps) as `param`
parameters and draw them. They do not import the datastore.
"""

from .curves import WindowedCurves
from .heatmap import Heatmap

__all__ = ["Heatmap", "WindowedCurves"]
