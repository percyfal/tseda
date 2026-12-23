"""Tests of the link between the highlight and the individuals table."""

import pandas as pd
import panel as pn
import pytest

from tseda.selection import Highlight, link_table_highlight

from test_individuals_table import make_tables  # isort: skip


def make_table(n=50, page_size=10):
    """Return a paginated table of n individuals with ids 100, 101, ..."""
    frame = pd.DataFrame(
        {"x": range(n)}, index=pd.Index(range(100, 100 + n), name="id")
    )
    return pn.widgets.Tabulator(
        frame, pagination="remote", page_size=page_size, selectable=True
    )


def ids(table):
    return sorted(int(table.value.index[p]) for p in table.selection)


def test_the_table_shows_the_highlight_and_goes_to_its_page():
    highlight = Highlight()
    table = make_table()
    link_table_highlight(highlight, table)
    highlight.set([123, 141])
    assert ids(table) == [123, 141]
    assert table.page == 3


def test_the_page_follows_the_sorting():
    highlight = Highlight()
    table = make_table()
    table.sorters = [{"field": "x", "dir": "desc"}]
    link_table_highlight(highlight, table)
    highlight.set([105])
    assert table.page == 5


def test_choosing_rows_sets_the_highlight_and_keeps_the_page():
    highlight = Highlight()
    table = make_table()
    link_table_highlight(highlight, table)
    table.page = 4
    table.selection = [31, 33]
    assert highlight.individuals == [131, 133]
    assert table.page == 4


def test_individuals_the_table_lacks_stay_in_the_model():
    highlight = Highlight()
    table = make_table()
    link_table_highlight(highlight, table)
    highlight.set([5, 110])
    assert ids(table) == [110]
    table.selection = [11]
    assert highlight.individuals == [5, 111]


def test_a_new_value_does_not_clear_the_highlight():
    highlight = Highlight()
    table = make_table()
    link_table_highlight(highlight, table)
    highlight.set([112, 120])
    table.value = table.value.copy()
    assert highlight.individuals == [112, 120]
    assert ids(table) == [112, 120]


def test_deselecting_all_rows_clears_the_highlight():
    highlight = Highlight()
    table = make_table()
    link_table_highlight(highlight, table)
    highlight.set([112])
    table.selection = []
    assert highlight.individuals == []


def test_unlink_stops_the_link():
    highlight = Highlight()
    table = make_table()
    unlink = link_table_highlight(highlight, table)
    unlink()
    highlight.set([112])
    assert table.selection == []


def test_the_individuals_table_is_linked_when_it_has_a_highlight():
    individuals_table, sample_sets_table = make_tables()
    highlight = Highlight()
    individuals_table.highlight = highlight
    tabulator = individuals_table._tabulator()
    highlight.set([2, 4])
    assert ids(tabulator) == [2, 4]
    # A new table replaces the link of the old one, which stays as it was.
    new = individuals_table._tabulator()
    highlight.set([1])
    assert ids(tabulator) == [2, 4]
    assert [int(new.value.index[p]) for p in new.selection] == [1]
