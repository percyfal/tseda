"""Small helpers shared by the plotting widgets."""

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence

import colorcet as cc

# Where a legend can be placed; "inside" puts it in the plot area and
# "none" hides it.
LEGEND_POSITIONS = ["right", "left", "top", "bottom", "inside", "none"]

# The side of a Bokeh figure that each outside position stands for.
_BOKEH_SIDES = {
    "right": "right",
    "left": "left",
    "top": "above",
    "bottom": "below",
}


def holoviews_legend_options(position: str) -> dict:
    """Return the HoloViews options that place the legend.

    HoloViews has no "inside" (it places such a legend in a corner) and
    hides a legend with a separate option.

    Args:
        position: One of `LEGEND_POSITIONS`.

    Returns:
        Keyword arguments for `.opts()`: `legend_position`, or
        `show_legend=False` to hide the legend.

    Examples:
        >>> holoviews_legend_options("inside")
        {'legend_position': 'top_right'}
        >>> holoviews_legend_options("bottom")
        {'legend_position': 'bottom'}
        >>> holoviews_legend_options("none")
        {'show_legend': False}
    """
    if position == "none":
        return {"show_legend": False}
    if position == "inside":
        return {"legend_position": "top_right"}
    return {"legend_position": position}


def place_legend(figure, position: str) -> None:
    """Place the legend of a Bokeh figure.

    Args:
        figure: Bokeh figure with a legend (made by `legend_label`).
        position: One of `LEGEND_POSITIONS`. "inside" keeps the legend in
            the plot area, in its top right corner; "none" hides it; the
            others put it outside, next to the axis on that side.

    Examples:
        >>> from bokeh.plotting import figure
        >>> fig = figure()
        >>> _ = fig.line([0, 1], [0, 1], legend_label="a")
        >>> place_legend(fig, "bottom")
        >>> [type(item).__name__ for item in fig.below]
        ['LinearAxis', 'Legend']
    """
    legend = figure.legend[0]
    if position == "none":
        legend.visible = False
        return
    if position == "inside":
        legend.location = "top_right"
    else:
        figure.add_layout(legend, _BOKEH_SIDES[position])
    legend.label_text_font_size = "12pt"


def check_unique_text(labels: Iterable[Hashable], widget: str, kind: str):
    """Check that labels stay distinct once converted to text.

    Plots show labels as text, so two labels that look the same (for
    example `1` and `"1"`) cannot be told apart. Convert the labels to
    text first (or to tuples of text) and pass the result here.

    Args:
        labels: The labels, already converted to text.
        widget: Name of the widget, for the error message.
        kind: What the labels are (e.g. "column" or "bar"), for the error
            message.

    Raises:
        ValueError: If a label occurs more than once.

    Examples:
        >>> check_unique_text(["a", "b"], "Heatmap", "column")
        >>> check_unique_text(["a", "a"], "Heatmap", "column")
        Traceback (most recent call last):
        ...
        ValueError: Heatmap column labels must be unique once converted to text; duplicated: ['a']
    """  # noqa: E501
    duplicates = sorted(
        str(label) for label, n in Counter(labels).items() if n > 1
    )
    if duplicates:
        raise ValueError(
            f"{widget} {kind} labels must be unique once converted to "
            f"text; duplicated: {duplicates}"
        )


def series_colors(
    columns: Sequence[Hashable], colors: Mapping[Hashable, str]
) -> list[str]:
    """Return one colour per column, using a palette for the rest.

    Args:
        columns: Column labels, in plotting order.
        colors: Colour of some of the columns, keyed by column label.

    Returns:
        Colours as hex strings, in the order of `columns`. A column
        without an entry in `colors` gets the colour at its position in a
        qualitative palette (repeated if there are more columns than
        colours).

    Examples:
        >>> series_colors(["a", "b"], {"b": "#000000"})[1]
        '#000000'
        >>> len(series_colors(["a", "b", "c"], {}))
        3
    """
    palette = cc.palette["glasbey_category10"]
    return [
        colors.get(column, palette[i % len(palette)])
        for i, column in enumerate(columns)
    ]
