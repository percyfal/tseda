"""Small helpers shared by the plotting widgets."""

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence

import colorcet as cc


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
