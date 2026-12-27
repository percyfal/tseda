"""Options that many plots and widgets share, as `param` mixins.

A widget or a plot opts into an option by listing the mixin among its
bases. It overrides only what differs, usually the default:

    class Bars(HasHeight, HasTitle, Viewer):
        height = param.Integer(default=300)

`param` keeps the bounds and the documentation of the parameter that is
redeclared, so the override does not repeat them.

The mixins only declare the parameters. A plot that redraws when an
option changes still lists the name in its `_watched`.
"""

import param
from bokeh.models import Range

from ._helpers import LEGEND_POSITIONS


class HasHeight(param.Parameterized):
    """Add a `height` option (pixels)."""

    height = param.Integer(
        default=400,
        bounds=(50, None),
        doc="Height in pixels of the plot.",
    )


class HasTitle(param.Parameterized):
    """Add a `title` option; an empty title shows none."""

    title = param.String(default="", doc="Title of the plot.")


class HasLegendPosition(param.Parameterized):
    """Add a `legend_position` option (see `LEGEND_POSITIONS`)."""

    legend_position = param.Selector(
        default="right",
        objects=LEGEND_POSITIONS,
        doc="Where to place the legend; `none` hides it.",
    )


class HasXRange(param.Parameterized):
    """Add an `x_range` option: a Bokeh range to share with other plots."""

    x_range = param.ClassSelector(
        class_=Range,
        default=None,
        doc=(
            "Bokeh range of the x axis. Give the same range to several "
            "plots or widgets to link their x axes: zooming or panning "
            "one does the same in the others. By default the plot has "
            "its own range, fitted to its data."
        ),
    )


class HasBorders(param.Parameterized):
    """Add `border_left` and `border_right` options (pixels)."""

    border_left = param.Integer(
        default=None,
        bounds=(0, None),
        allow_None=True,
        doc=(
            "Minimum space in pixels left of the plot area. Give the same "
            "value as to a plot above or below, so that the axes line up."
        ),
    )
    border_right = param.Integer(
        default=None,
        bounds=(0, None),
        allow_None=True,
        doc=(
            "Minimum space in pixels right of the plot area, in addition "
            "to a colour bar at the right. Give the same value as to a "
            "plot above or below, so that the axes line up."
        ),
    )


class HasColorbarPosition(param.Parameterized):
    """Add a `colorbar_position` option."""

    colorbar_position = param.Selector(
        default="right",
        objects=["right", "left", "top", "bottom"],
        doc=(
            "Where to place the colour bar. A bar at the top or bottom "
            "leaves the width of the plot area alone, so that it can be "
            "lined up with a plot above or below."
        ),
    )
