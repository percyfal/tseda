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
