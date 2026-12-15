"""Tests for the application object."""

import panel as pn

from tseda import app, datastore
from tseda.selection import Highlight


def make_app(ds):
    return app.DataStoreApp(
        datastore=ds,
        title="TSEda Datastore App",
        views=[datastore.IndividualsTable],
    )


def test_every_page_gets_the_one_highlight_of_the_app(ds):
    component = make_app(ds)
    assert isinstance(component.highlight, Highlight)
    assert component.pages
    for page in component.pages.values():
        assert page.highlight is component.highlight


def test_the_highlight_of_the_app_knows_the_nodes_of_every_individual(ds):
    nodes = make_app(ds).highlight.individual_nodes
    for individual in (0, 5):
        assert nodes[individual] == list(
            ds.tsm.ts.individual(individual).nodes
        )


def test_the_map_and_the_bars_of_the_igna_page_share_it(ds):
    component = make_app(ds)
    page = component.pages["iGNN"]
    assert page.geomap.highlight is component.highlight
    assert page.vbar.highlight is component.highlight


class UpdatingOnly:
    """Stands in for a table's `data`: only `rx.updating` may be used.

    The app still watches `updating` of the tables to hold the document
    (see `DataStoreApp._hold_while`); everything else is read from the
    model.
    """

    def __init__(self, real):
        self._real = real

    @property
    def rx(self):
        real = self._real.rx

        class Rx:
            updating = staticmethod(real.updating)

            def __getattr__(self, name):
                raise AssertionError(
                    f"The app read the legacy tables (rx.{name})."
                )

        return Rx()


def test_the_app_does_not_read_the_legacy_tables(ds):
    ds.individuals_table.data = UpdatingOnly(ds.individuals_table.data)
    ds.sample_sets_table.data = UpdatingOnly(ds.sample_sets_table.data)
    component = make_app(ds)
    nodes = component.highlight.param.values()["individual_nodes"]
    individuals = ds.selection.individuals
    assert set(nodes) == set(individuals.index)
    assert nodes[0] == list(individuals["nodes"][0])
    for title, page in component.pages.items():
        assert page.highlight is component.highlight, title


def test_a_change_of_the_model_works_without_a_server_session(ds):
    # No document: a script, a notebook or a test. The app used to call
    # `hold` on None when the tables were replaced.
    make_app(ds)
    assert pn.state.curdoc is None
    ds.selection.override(0, False)
    ds.selection.add_sample_set("New")
    assert not ds.selection.individuals.selected[0]


class StubDocument:
    """Records what the app asks of a Bokeh document."""

    def __init__(self):
        self.calls = []

    def hold(self):
        self.calls.append("hold")

    def unhold(self):
        self.calls.append("unhold")


def test_the_app_holds_the_document_while_the_tables_are_replaced(
    ds, monkeypatch
):
    document = StubDocument()
    monkeypatch.setattr(pn.state, "_curdoc", document, raising=False)
    monkeypatch.setattr(
        type(pn.state), "curdoc", property(lambda self: document)
    )
    app.DataStoreApp._hold_while(True)
    app.DataStoreApp._hold_while(False)
    assert document.calls == ["hold", "unhold"]
