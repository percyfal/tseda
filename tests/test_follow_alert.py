"""A view that shows an alert follows the selection while it is shown.

A view that needs sample sets shows an alert while too few are selected.
When the selection changes and the view is mounted in a browser, the alert
has to give way to the plot, and the plot to the alert.
"""

import panel as pn
import pytest

from tseda.vpages.coalescence import CoalescenceRates, WindowedCoalescence
from tseda.vpages.ignn import VBar
from tseda.vpages.stats import DensityStats, MultiwayStats, OnewayStats
from tseda.vpages.structure import GNN, Fst

VIEWS = [
    OnewayStats,
    MultiwayStats,
    DensityStats,
    GNN,
    Fst,
    VBar,
    CoalescenceRates,
    WindowedCoalescence,
]


def alert_of(view):
    """Return the alert that the view shows when too few sets are chosen."""
    return getattr(view, "sample_select_warning", None) or view.warning_pane


def mount(view):
    """Show a view as a browser does and return the container it is in."""
    holder = pn.Column(view)
    holder.get_root()
    return holder


def shown_content(view):
    """Return what the mounted view shows now."""
    return view._column[0]


def choose_all(ds):
    ds.selection.choose_sets(list(ds.selection.names()))


def choose_none(ds):
    ds.selection.choose_sets([])


@pytest.mark.parametrize("view_class", VIEWS)
def test_the_plot_replaces_the_alert_when_sets_are_selected(ds, view_class):
    choose_none(ds)
    view = view_class(datastore=ds)
    holder = mount(view)
    assert shown_content(view) is alert_of(view)
    choose_all(ds)
    assert shown_content(view) is view.plot.__panel__()
    assert holder is not None


@pytest.mark.parametrize("view_class", VIEWS)
def test_the_alert_replaces_the_plot_when_the_sets_are_deselected(
    ds, view_class
):
    choose_all(ds)
    view = view_class(datastore=ds)
    mount(view)
    assert shown_content(view) is view.plot.__panel__()
    choose_none(ds)
    assert shown_content(view) is alert_of(view)


@pytest.mark.parametrize("view_class", VIEWS)
def test_a_hidden_view_is_left_alone_and_catches_up_when_shown(ds, view_class):
    choose_none(ds)
    view = view_class(datastore=ds)
    holder = mount(view)
    holder[:] = [pn.pane.Markdown("another page")]  # the view is hidden
    choose_all(ds)
    assert shown_content(view) is alert_of(view)  # not drawn while hidden
    view.__panel__()  # shown again
    assert shown_content(view) is view.plot.__panel__()


@pytest.mark.parametrize("view_class", VIEWS)
def test_a_view_has_its_own_column(ds, view_class):
    first = view_class(datastore=ds)
    second = view_class(datastore=ds)
    assert first.__panel__() is not second.__panel__()
    assert first.__panel__() is first.__panel__()
