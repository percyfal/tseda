"""Tests that the pages do not share widgets with each other.

Widgets defined in a class body belong to the class. Two browser sessions
would then share the text and visibility of an alert. The pages list such
widgets in `own_widgets` and get their own copies.
"""

import panel as pn
import pytest

from tseda.vpages.ignn import GNNHaplotype, VBar
from tseda.vpages.stats import MultiwayStats, OnewayStats
from tseda.vpages.structure import GNN, Fst
from tseda.vpages.trees import Tree

PAGES = [
    (GNN, ["warning_pane"]),
    (Fst, ["warning_pane"]),
    (OnewayStats, ["sample_select_warning"]),
    (MultiwayStats, ["sample_select_warning"]),
    (GNNHaplotype, ["warning_pane", "individual_id_warning"]),
    (VBar, ["warning_pane"]),
    (Tree, ["position_index_warning", "advanced_warning"]),
]


@pytest.mark.parametrize(("page_class", "names"), PAGES)
def test_every_widget_in_the_list_belongs_to_the_page(ds, page_class, names):
    first = page_class(datastore=ds)
    second = page_class(datastore=ds)
    for name in names:
        assert name in page_class.own_widgets
        assert getattr(first, name) is not getattr(second, name)
        assert getattr(first, name) is not getattr(page_class, name)


@pytest.mark.parametrize(("page_class", "names"), PAGES)
def test_a_change_of_a_widget_stays_with_its_page(ds, page_class, names):
    first = page_class(datastore=ds)
    second = page_class(datastore=ds)
    for name in names:
        alert = getattr(first, name)
        shown = alert.visible
        alert.visible = not shown
        alert.object = "changed in the first page"
        assert getattr(second, name).visible is shown
        assert getattr(second, name).object != "changed in the first page"
        assert getattr(page_class, name).object != "changed in the first page"


def test_the_individual_id_warning_text_is_not_shared(ds):
    first = GNNHaplotype(datastore=ds)
    second = GNNHaplotype(datastore=ds)
    first.individual_id_warning.object = "No individual 99"
    first.individual_id_warning.visible = True
    assert second.individual_id_warning.object == ""
    assert second.individual_id_warning.param.values()["visible"] is False


def test_the_controls_of_the_trees_page_are_still_its_own(ds):
    first = Tree(datastore=ds)
    second = Tree(datastore=ds)
    first.num_trees.value = 3
    first.y_axis.value = False
    assert second.num_trees.value == 1
    assert second.y_axis.value is True
    assert first.slider is not second.slider
    assert first.search_by is not second.search_by


def test_the_sidebar_follows_the_search_by_of_its_own_page(ds):
    first = Tree(datastore=ds)
    second = Tree(datastore=ds)
    first_sidebar = pn.panel(first.sidebar)
    second_sidebar = pn.panel(second.sidebar)
    before = second_sidebar._pane
    first.search_by.value = "Tree Index"
    assert first.search_by.value == "Tree Index"
    assert second.search_by.value != "Tree Index"
    assert second_sidebar._pane is before
    first_fields = {
        widget.name for widget in first_sidebar._pane.select(pn.widgets.Widget)
    }
    second_fields = {
        widget.name
        for widget in second_sidebar._pane.select(pn.widgets.Widget)
    }
    assert "Tree index" in first_fields
    assert "Tree index" not in second_fields
