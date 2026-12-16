"""Tests for the helpers shared by the plotting widgets."""

import colorcet as cc
import pytest

from tseda.widgets._helpers import check_unique_text, series_colors


def test_unique_labels_pass():
    check_unique_text(["a", "b", ("c", "d")], "Widget", "bar")


def test_duplicates_are_reported_sorted_with_widget_and_kind():
    with pytest.raises(ValueError, match="unique") as error:
        check_unique_text(["b", "a", "b", "a", "c"], "Widget", "column")
    assert str(error.value) == (
        "Widget column labels must be unique once converted to text; "
        "duplicated: ['a', 'b']"
    )


def test_duplicate_tuples_are_reported_as_text():
    with pytest.raises(ValueError, match="duplicated"):
        check_unique_text([("g", "x"), ("g", "x")], "Widget", "bar")


def test_given_colors_are_used_and_the_rest_come_from_the_palette():
    colors = series_colors(["a", "b", "c"], {"b": "#123456"})
    assert colors[1] == "#123456"
    assert colors[0] != colors[2]
    assert all(color.startswith("#") for color in colors)


def test_the_palette_position_is_the_column_position():
    # Giving a colour to one column does not shift the others.
    assert (
        series_colors(["a", "b"], {})[0]
        == series_colors(["a", "b"], {"b": "#000000"})[0]
    )


def test_more_columns_than_palette_colors_repeat_colors():
    size = len(cc.palette["glasbey_category10"])
    colors = series_colors(list(range(size + 2)), {})
    assert len(colors) == size + 2
    assert colors[size] == colors[0]
