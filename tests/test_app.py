"""Tests for the application object."""

import gc
import weakref

import pandas as pd
import panel as pn

from tseda import app
from tseda.app import create_app
from tseda.selection import Highlight, SelectionDescription
from tseda.vpages.map import MAP_SECTION_HEIGHT


def make_app(ds):
    return app.DataStoreApp(datastore=ds, title="TSEda Datastore App")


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


def test_the_map_and_the_table_of_the_individuals_page_share_it(ds):
    component = make_app(ds)
    page = component.pages["Individuals & sets"]
    assert page.geomap.highlight is component.highlight
    assert page.individuals_table.highlight is component.highlight
    # Brushing the map reaches the model, and so the table.
    page.geomap.plot.highlighted = [3]
    assert component.highlight.individuals == [3]


def test_the_app_does_not_read_the_legacy_tables(no_legacy_tables):
    ds = no_legacy_tables
    component = make_app(ds)
    nodes = component.highlight.param.values()["individual_nodes"]
    individuals = ds.selection.individuals
    assert set(nodes) == set(individuals.index)
    assert nodes[0] == list(individuals["nodes"][0])
    for title, page in component.pages.items():
        assert page.highlight is component.highlight, title


def test_a_change_of_the_model_works_without_a_server_session(ds):
    # No document: a script, a notebook or a test. (The app used to hold the
    # document while the tables were replaced, which needs one.)
    make_app(ds)
    assert pn.state.curdoc is None
    ds.selection.override(0, False)
    ds.selection.add_sample_set("New")
    assert not ds.selection.individuals.selected[0]


def test_every_session_gets_its_own_app(tsm):
    first = create_app(tsm)
    second = create_app(tsm)
    assert first.datastore is not second.datastore
    assert first.datastore.selection is not second.datastore.selection
    assert first.highlight is not second.highlight
    assert first.datastore.tsm is second.datastore.tsm  # the model is shared
    for title, page in first.pages.items():
        assert page is not second.pages[title]


def test_a_change_in_one_session_does_not_reach_another(tsm):
    first = create_app(tsm)
    second = create_app(tsm)
    first_selection = first.datastore.selection
    second_selection = second.datastore.selection
    ids = list(first_selection.sample_sets_of())
    first_selection.choose_sets(ids[:1])
    first_selection.add_sample_set("only in the first")
    assert second_selection.version == 0
    assert second_selection.description == SelectionDescription()
    assert list(second_selection.sample_sets_of()) == ids
    assert "only in the first" not in second_selection.names().values()
    sample_sets = pd.DataFrame(second.datastore.sample_sets_table.table)
    assert "only in the first" not in sample_sets["name"].tolist()
    individuals = pd.DataFrame(second.datastore.individuals_table.table)
    assert bool(individuals["selected"].astype(bool).all())


def test_a_session_is_freed_when_it_is_dropped(tsm):
    session = create_app(tsm)
    references = [
        weakref.ref(session),
        weakref.ref(session.datastore),
        weakref.ref(session.datastore.selection),
        weakref.ref(session.pages["Individuals & sets"]),
    ]
    del session
    gc.collect()
    assert [reference() is None for reference in references] == [True] * 4


def test_the_annotations_reach_the_statistics_plots(tsm):
    table = pd.DataFrame({"start": [10, 50], "end": [40, 90]})
    session = create_app(tsm, annotations=table)
    assert session.datastore.annotations is table
    statistics = session.pages["Statistics"]
    assert statistics.oneway.plot.annotations is table
    assert statistics.multiway.plot.annotations is table


def test_there_are_no_annotations_by_default(tsm):
    session = create_app(tsm)
    assert session.datastore.annotations is None


def test_the_accessible_regions_reach_the_statistics_plots(tsm):
    table = pd.DataFrame({"start": [0], "end": [500_000]})
    session = create_app(tsm, accessible=table)
    assert session.datastore.accessible is table
    statistics = session.pages["Statistics"]
    assert statistics.oneway.plot.accessible is table
    assert statistics.multiway.plot.accessible is table
    assert statistics.density.plot.accessible is table
    assert statistics.oneway.plot.accessibility().iloc[0]["length"] > 0


def test_the_positional_arguments_of_create_app_keep_their_order(tsm):
    # `accessible` was added last: the fourth and fifth positional
    # arguments are still `show_map` and `configs`.
    session = create_app(tsm, "Title", None, False, False)
    assert session.show_map is False
    assert session.config_card is None
    assert session.datastore.accessible is None


def test_all_of_the_sequence_is_used_by_default(tsm):
    session = create_app(tsm)
    assert session.datastore.accessible is None
    statistics = session.pages["Statistics"]
    assert statistics.oneway.plot.accessible is None
    assert statistics.multiway.plot.accessible is None
    assert statistics.density.plot.accessible is None


def test_the_main_area_is_not_painted_as_a_grey_card(ds):
    # The default "card" layout makes the area around the pages grey.
    template = make_app(ds).view()
    assert template.main_layout is None


def names_of(layout):
    """Return the names of the sections of the accordions of a page."""
    return [
        section.name
        for accordion in layout.select(pn.Accordion)
        for section in accordion.objects
    ]


def test_the_map_is_shown_by_default(ds):
    component = make_app(ds)
    for title in ("Individuals & sets", "iGNN"):
        page = component.pages[title]
        assert page.geomap is not None
        assert "Geomap" in names_of(page.__panel__())


def map_section_of(page):
    """Return the section of a page that holds the map, and the map's box."""
    section = next(
        section
        for accordion in page.__panel__().select(pn.Accordion)
        for section in accordion.objects
        if section.name == "Geomap"
    )
    return section, section.objects[0]


def test_the_map_section_has_room_for_the_whole_map(ds):
    # The map is `MapPlot.height` pixels tall. A box that scales both ways
    # (`scale_both`) squeezed it to less than half of that, and a section
    # no taller than the map cut off its caption.
    component = make_app(ds)
    for title in ("Individuals & sets", "iGNN"):
        page = component.pages[title]
        section, box = map_section_of(page)
        assert box.sizing_mode == "stretch_width"
        assert section.min_height >= page.geomap.plot.height + 100
        assert section.min_height == MAP_SECTION_HEIGHT


def test_a_page_without_a_map_has_neither_map_nor_map_options(ds):
    shown = DataStoreApp_without_map(ds)
    with_map = make_app(ds)
    for title in ("Individuals & sets", "iGNN"):
        page = shown.pages[title]
        assert page.geomap is None
        assert "Geomap" not in names_of(page.__panel__())
        assert len(page.sidebar()) == len(with_map.pages[title].sidebar()) - 1
    # The other sections of the pages are still there.
    assert "Individuals Table" in names_of(
        shown.pages["Individuals & sets"].__panel__()
    )
    assert "VBar Plot" in names_of(shown.pages["iGNN"].__panel__())


def DataStoreApp_without_map(ds):  # noqa: N802 (reads like the class it makes)
    return app.DataStoreApp(
        datastore=ds, title="TSEda Datastore App", show_map=False
    )


def test_create_app_passes_show_map_on(tsm):
    assert create_app(tsm, show_map=False).pages["iGNN"].geomap is None
    assert create_app(tsm).pages["iGNN"].geomap is not None


def test_the_cards_are_white_not_the_grey_of_the_design_system(ds):
    # The FAST design system paints the body of cards and accordions with
    # `--neutral-fill-layer-rest` (#f7f7f7).
    template = make_app(ds).view()
    assert "--neutral-fill-layer-rest: #ffffff" in "".join(
        template.config.raw_css
    )


def test_the_title_bars_have_the_green_of_the_sidebar(ds):
    template = make_app(ds).view()
    assert template.design is app.TsedaFast
    modifiers = app.TsedaFast.modifiers
    for component in (pn.Accordion, pn.Card):
        assert (
            modifiers[component]["header_background"]
            == app.config.SIDEBAR_BACKGROUND
        )
        assert (
            modifiers[component]["active_header_background"]
            == app.config.SIDEBAR_BACKGROUND
        )


def test_the_design_finds_its_files(ds):
    # A subclass of a Panel design looks for its files under its own name.
    resources = make_app(ds).view().resolve_resources()
    modules = list(resources["js_modules"].values())
    assert any(url.endswith("fast/js/fast_design.js") for url in modules)
