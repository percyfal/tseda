"""Tests for the card that saves and loads configurations."""

import shutil

import pytest

from tseda import app
from tseda.config_card import ConfigCard, file_info, new_problems
from tseda.model import TSModel
from tseda.selection import SelectionDescription
from tseda.selection_store import ConfigStore, ConfigStoreError, FileInfo


@pytest.fixture
def store(tmp_path):
    return ConfigStore(tmp_path / "data.tseda")


@pytest.fixture
def card(ds, store):
    return ConfigCard(
        selection=ds.selection, store=store, file=file_info(ds.tsm)
    )


def save_as(card, name):
    card.name_input.value_input = name
    card.save_button.param.trigger("clicks")


def load(card, name=None):
    if name is not None:
        card.select.value = name
    card.load_button.param.trigger("clicks")


def make_choices(selection, name="mine"):
    """Add a sample set and move the first individual into it."""
    set_id = selection.add_sample_set(name)
    selection.assign(int(selection.base_individuals.index[0]), set_id)
    return set_id


def text(card):
    return card.message.object


# Saving.


def test_a_new_card_has_nothing_to_load_and_no_message(card):
    assert list(card.select.options) == []
    assert card.select.value is None
    assert card.load_button.disabled is True
    assert card.delete_button.disabled is True
    assert card.message.visible is False


def test_save_stores_the_current_choices_and_the_file(card, ds, store):
    make_choices(ds.selection)
    save_as(card, "first")
    saved = store.load("first")
    assert saved.description == ds.selection.description
    assert saved.description != SelectionDescription()
    assert saved.file == file_info(ds.tsm)
    assert card.message.visible is True
    assert card.message.alert_type == "success"
    assert "Saved the configuration 'first'" in text(card)


def test_the_name_that_is_typed_counts_before_enter_is_pressed(card, store):
    card.name_input.value = ""
    card.name_input.value_input = "typed"
    card.save_button.param.trigger("clicks")
    assert store.names() == ["typed"]


def test_a_cleared_box_does_not_save_under_the_name_that_was_committed(
    card, ds, store
):
    card.name_input.value = "foo"
    card.name_input.value_input = "foo"
    card.save_button.param.trigger("clicks")
    kept = store.load("foo").description
    make_choices(ds.selection)
    card.name_input.value_input = ""
    assert card.name_input.value == "foo"
    card.save_button.param.trigger("clicks")
    assert store.load("foo").description == kept
    assert store.names() == ["foo"]
    assert card.message.alert_type == "warning"
    assert "Give the configuration a name" in text(card)


@pytest.mark.parametrize("name", ["", "   "])
def test_an_empty_name_warns_and_writes_nothing(card, store, name):
    save_as(card, name)
    assert card.message.alert_type == "warning"
    assert "Give the configuration a name" in text(card)
    assert not store.sidecar.exists()


def test_saving_again_under_a_name_replaces_it_and_says_so(card, ds, store):
    save_as(card, "a")
    make_choices(ds.selection)
    save_as(card, "a")
    assert store.names() == ["a"]
    assert store.load("a").description == ds.selection.description
    assert "Replaced the configuration 'a'" in text(card)


def test_the_list_shows_the_saved_names_and_the_one_just_saved(card):
    save_as(card, "a")
    save_as(card, "b")
    assert list(card.select.options) == ["a", "b"]
    assert card.select.value == "b"
    assert card.load_button.disabled is False


def test_a_new_card_lists_what_an_earlier_one_saved(ds, store):
    first = ConfigCard(
        selection=ds.selection, store=store, file=file_info(ds.tsm)
    )
    save_as(first, "a")
    second = ConfigCard(
        selection=ds.selection, store=store, file=file_info(ds.tsm)
    )
    assert list(second.select.options) == ["a"]
    assert second.select.value == "a"


# Loading.


def test_load_restores_the_choices(card, ds):
    make_choices(ds.selection)
    saved = ds.selection.description
    save_as(card, "a")
    ds.selection.restore()
    assert ds.selection.description != saved
    load(card)
    assert ds.selection.description == saved
    assert card.message.alert_type == "success"
    assert "Loaded the configuration 'a'" in text(card)


def test_each_configuration_loads_its_own_choices(card, ds):
    make_choices(ds.selection, "one")
    first = ds.selection.description
    save_as(card, "a")
    ds.selection.restore()
    make_choices(ds.selection, "two")
    second = ds.selection.description
    save_as(card, "b")
    load(card, "a")
    assert ds.selection.description == first
    load(card, "b")
    assert ds.selection.description == second


def test_loading_makes_the_configuration_the_one_used_last(card, store):
    save_as(card, "a")
    save_as(card, "b")
    load(card, "a")
    assert store.last_used() == "a"


def test_loading_with_nothing_chosen_warns(card, ds):
    before = ds.selection.description
    load(card)
    assert card.message.alert_type == "warning"
    assert ds.selection.description == before


def test_what_does_not_fit_is_left_out_and_said(card, ds, store):
    known = int(ds.selection.base_individuals.index[0])
    description = SelectionDescription(
        assignments={known: 0, 99999: 0}, renamed={7777: "x"}
    )
    store.save("old", description, file_info(ds.tsm))
    card._refresh()
    load(card, "old")
    assert dict(ds.selection.description.assignments) == {known: 0}
    assert not ds.selection.description.renamed
    assert card.message.alert_type == "warning"
    assert "1 individual assignment left out" in text(card)
    assert "1 rename left out" in text(card)


def test_a_configuration_for_another_file_says_so(card, ds, store):
    other = FileInfo("other.tseda", 5, 2, 10.0)
    store.save("old", SelectionDescription(), other)
    card._refresh()
    load(card, "old")
    assert card.message.alert_type == "warning"
    assert "Saved for the file 'other.tseda'" in text(card)


def test_a_configuration_that_gives_two_sets_one_name_is_not_loaded(
    card, ds, store
):
    base = ds.selection.base_individuals
    first = base[base["population"] == base["population"].iloc[0]]
    name = ds.selection.base_sample_sets["name"].loc[
        first["population"].iloc[0]
    ]
    description = SelectionDescription(
        added_sets={9000: (name, "#ff0000")},
        assignments={int(base.index[-1]): 9000},
    )
    store.save("clash", description, file_info(ds.tsm))
    card._refresh()
    before = ds.selection.description
    load(card, "clash")
    assert ds.selection.description == before
    assert card.message.alert_type == "danger"
    assert "was not loaded" in text(card)
    assert "share the name" in text(card)


def test_a_problem_that_the_data_has_without_choices_does_not_block(
    ds_unnamed, store
):
    card = ConfigCard(
        selection=ds_unnamed.selection,
        store=store,
        file=file_info(ds_unnamed.tsm),
    )
    assert ds_unnamed.selection.problems() != []
    set_id = ds_unnamed.selection.add_sample_set("mine")
    save_as(card, "a")
    ds_unnamed.selection.restore()
    load(card)
    assert set_id in ds_unnamed.selection.description.added_sets
    assert card.message.alert_type == "success"


def test_new_problems_counts_only_what_the_choices_cause(ds):
    assert new_problems(SelectionDescription(), ds.selection) == []


def test_a_part_of_the_app_that_fails_to_follow_is_reported(card, ds):
    make_choices(ds.selection)
    saved = ds.selection.description
    save_as(card, "a")
    ds.selection.restore()

    def fail(event):
        raise RuntimeError("a view broke")

    ds.selection.param.watch(fail, "version")
    load(card)
    assert ds.selection.description == saved
    assert card.message.alert_type == "danger"
    assert "failed to follow: a view broke" in text(card)


def test_choices_that_the_selection_refuses_are_a_message(
    card, ds, monkeypatch
):
    save_as(card, "a")
    make_choices(ds.selection)
    before = ds.selection.description

    def refuse(description):
        raise ValueError("no")

    monkeypatch.setattr(ds.selection, "set_description", refuse)
    load(card)
    assert ds.selection.description == before
    assert card.message.alert_type == "danger"
    assert "could not be applied: no" in text(card)


def save_for_another_session(store, name):
    """Save a configuration as a second session would."""
    store.save(name, SelectionDescription(), FileInfo("x.tseda", 1, 1, 1.0))


def test_a_failed_save_still_shows_what_another_session_saved(
    card, store, monkeypatch
):
    save_as(card, "a")
    save_for_another_session(store, "theirs")
    monkeypatch.setattr(
        store,
        "save",
        lambda *args: (_ for _ in ()).throw(
            ConfigStoreError("Cannot write it")
        ),
    )
    save_as(card, "b")
    assert list(card.select.options) == ["a", "theirs"]
    assert card.select.value == "a"
    assert "Cannot write it" in text(card)


def test_a_configuration_that_is_not_loaded_refreshes_the_list(
    card, ds, store
):
    save_as(card, "a")
    store.save(
        "clash",
        SelectionDescription(
            added_sets={
                9000: (ds.selection.base_sample_sets["name"].iloc[0], "red")
            },
            assignments={int(ds.selection.base_individuals.index[-1]): 9000},
        ),
    )
    save_for_another_session(store, "theirs")
    card.select.value = "clash"
    load(card)
    assert "was not loaded" in text(card)
    assert "theirs" in card.select.options
    assert card.select.value == "clash"


def test_a_view_that_fails_to_follow_still_refreshes_the_list(card, ds, store):
    save_as(card, "a")
    save_for_another_session(store, "theirs")

    def fail(event):
        raise RuntimeError("a view broke")

    make_choices(ds.selection)
    ds.selection.param.watch(fail, "version")
    load(card, "a")
    assert "failed to follow" in text(card)
    assert "theirs" in card.select.options


def test_a_refresh_keeps_the_chosen_name(card, store):
    save_as(card, "a")
    save_as(card, "b")
    card.select.value = "a"
    save_for_another_session(store, "theirs")
    card._refresh()
    assert card.select.value == "a"


# An id that does not fit the table of the data.


def save_big_id(card, ds, store, name="big"):
    individual = int(ds.selection.base_individuals.index[0])
    store.save(
        name,
        SelectionDescription(
            added_sets={2**63: ("huge", "#ff0000")},
            assignments={individual: 2**63},
        ),
    )
    card._refresh()


def test_an_id_that_does_not_fit_is_a_message_and_changes_nothing(
    card, ds, store
):
    save_as(card, "a")
    save_big_id(card, ds, store)
    store.use("a")
    before = ds.selection.description
    load(card, "big")
    assert ds.selection.description == before
    assert card.message.alert_type == "danger"
    assert "'big' was not loaded" in text(card)
    assert "cannot be used" in text(card)
    assert store.last_used() == "a"


def test_an_id_that_does_not_fit_does_not_stop_the_start(card, ds, store):
    save_big_id(card, ds, store)
    store.use("big")
    before = ds.selection.description
    fresh = ConfigCard(
        selection=ds.selection, store=store, file=file_info(ds.tsm)
    )
    assert fresh.load_last() is False
    assert ds.selection.description == before
    assert "cannot be used" in text(fresh)


# Deleting.


def test_delete_removes_the_chosen_configuration(card, store):
    save_as(card, "a")
    save_as(card, "b")
    card.select.value = "a"
    card.delete_button.param.trigger("clicks")
    assert store.names() == ["b"]
    assert list(card.select.options) == ["b"]
    assert "Deleted the configuration 'a'" in text(card)


def test_deleting_the_last_one_leaves_nothing_to_load(card):
    save_as(card, "a")
    card.delete_button.param.trigger("clicks")
    assert card.select.value is None
    assert card.load_button.disabled is True
    assert card.delete_button.disabled is True


def test_delete_with_nothing_chosen_warns(card):
    card.delete_button.param.trigger("clicks")
    assert card.message.alert_type == "warning"


# A file that is damaged or cannot be written.


def test_a_damaged_sidecar_is_a_message_and_changes_nothing(ds, store):
    store.sidecar.write_text("{not json")
    before = ds.selection.description
    card = ConfigCard(
        selection=ds.selection, store=store, file=file_info(ds.tsm)
    )
    assert card.message.alert_type == "danger"
    assert "not valid JSON" in text(card)
    assert card.load_last() is False
    save_as(card, "a")
    assert card.message.alert_type == "warning"
    assert ds.selection.description == before
    assert store.sidecar.read_text() == "{not json"


def test_a_configuration_that_is_invalid_is_not_loaded(card, ds, store):
    save_as(card, "a")
    store.sidecar.write_text(
        store.sidecar.read_text().replace('"overrides": {}', '"overrides": 3')
    )
    before = ds.selection.description
    load(card)
    assert ds.selection.description == before
    assert card.message.alert_type == "danger"
    assert "'a'" in text(card)


def test_a_failed_write_is_a_message(card, ds, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr("os.replace", fail)
    save_as(card, "a")
    assert card.message.alert_type == "warning"
    assert "Read-only file system" in text(card)


# The start of a session.


def test_load_last_opens_the_one_used_last(card, ds, store):
    make_choices(ds.selection)
    saved = ds.selection.description
    save_as(card, "a")
    ds.selection.restore()
    fresh = ConfigCard(
        selection=ds.selection, store=store, file=file_info(ds.tsm)
    )
    assert fresh.load_last() is True
    assert ds.selection.description == saved
    assert "Loaded the configuration 'a' (used last)" in text(fresh)


def test_load_last_with_nothing_saved_is_quiet(card, ds):
    before = ds.selection.description
    assert card.load_last() is False
    assert card.message.visible is False
    assert ds.selection.description == before


def test_the_card_is_one_object(card):
    assert card.__panel__() is card.__panel__()


# The app.


@pytest.fixture
def datafile(tmp_path, tsedafile):
    """A copy of the data file, so that the sidecar is not written to tests."""
    path = tmp_path / "copy.tseda"
    shutil.copy(tsedafile, path)
    return path


def test_a_second_session_opens_what_the_first_saved(datafile):
    first = app.create_app(TSModel(datafile))
    make_choices(first.datastore.selection)
    saved = first.datastore.selection.description
    save_as(first.config_card, "mine")
    assert datafile.with_name("copy.tseda.configs.json").exists()
    second = app.create_app(TSModel(datafile))
    assert second.datastore.selection.description == saved
    other = app.create_app(TSModel(datafile))
    assert other.datastore.selection is not second.datastore.selection


def test_no_card_and_no_loading_without_configs(datafile):
    first = app.create_app(TSModel(datafile))
    make_choices(first.datastore.selection)
    save_as(first.config_card, "mine")
    second = app.create_app(TSModel(datafile), configs=False)
    assert second.config_card is None
    assert second.datastore.selection.description == SelectionDescription()
    for page in second.pages.values():
        assert page.config_card is None


def test_only_the_individuals_page_shows_the_card(datafile):
    component = app.create_app(TSModel(datafile))
    shown = {}
    for title, page in component.pages.items():
        assert page.config_card is component.config_card
        sidebar = page.sidebar()
        shown[title] = any(
            item is component.config_card.__panel__()
            for item in sidebar.objects
        )
    assert [title for title, yes in shown.items() if yes] == [
        "Individuals & sets"
    ]


def test_the_tables_of_a_session_have_the_set_that_was_loaded(datafile):
    first = app.create_app(TSModel(datafile))
    set_id = make_choices(first.datastore.selection, "early")
    save_as(first.config_card, "mine")
    second = app.create_app(TSModel(datafile))
    assert set_id in second.datastore.sample_sets_table.table.index


def test_the_last_one_is_loaded_before_the_first_page_is_built(
    datafile, monkeypatch
):
    first = app.create_app(TSModel(datafile))
    make_choices(first.datastore.selection)
    save_as(first.config_card, "mine")
    events = []
    original = ConfigCard.load_last

    def load_last(self):
        events.append("load")
        return original(self)

    class Spy(app.vpages.PAGES[0]):
        def __init__(self, **params):
            events.append("page")
            super().__init__(**params)

    monkeypatch.setattr(ConfigCard, "load_last", load_last)
    monkeypatch.setattr(app.vpages, "PAGES", [Spy, *app.vpages.PAGES[1:]])
    app.create_app(TSModel(datafile))
    assert events == ["load", "page"]
