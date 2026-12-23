"""Tests of the individuals table as a view of the `Selection` model."""

import numpy as np
import pandas as pd
import panel as pn
import pytest
from panel.models.tabulator import TableEditEvent

from tseda import datastore
from tseda.selection import individual_colors, sample_sets_of
from tseda.selection_model import Selection
from tseda.vpages.map import GeoMap

# Individuals 0 to 6 are in populations 1, 0, 1, -1, 2, 0 and 2; the sample
# sets table has the sets 0, 1 and 2 (A, B and C). Individual 3 has no set.


def make_tables(names=("A", "B", "C")):
    """Return an individuals table and a sample sets table."""
    individuals = pd.DataFrame(
        {
            "id": range(7),
            "nodes": [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10], []],
            "population": [1, 0, 1, -1, 2, 0, 2],
            "sample_set_id": [1, 0, 1, -1, 2, 0, 2],
            "selected": [True] * 7,
            "longitude": [None] * 7,
            "latitude": [None] * 7,
            "name": [f"ind{i}" for i in range(7)],
        }
    )
    sample_sets = pd.DataFrame(
        {
            "sample_set_id": [0, 1, 2],
            "name": list(names),
            "color": ["#aa0000", "#00aa00", "#0000aa"],
            "predefined": [True, True, True],
        }
    )
    sample_sets_table = datastore.SampleSetsTable(table=sample_sets)
    individuals_table = datastore.IndividualsTable(
        table=individuals, sample_sets_table=sample_sets_table
    )
    return individuals_table, sample_sets_table


@pytest.fixture
def store():
    individuals_table, sample_sets_table = make_tables()
    return datastore.DataStore(
        tsm=None,
        individuals_table=individuals_table,
        sample_sets_table=sample_sets_table,
    )


def click(button):
    """Click a button, as the browser does."""
    button.param.trigger("value")


def selected_ids(table):
    data = table.table
    return data.index[data.selected].tolist()


# ---------------------------------------------------------------------------
# The table follows the model
# ---------------------------------------------------------------------------


def test_the_table_shows_the_individuals_of_the_selection(store):
    table = store.individuals_table
    assert table.selection is store.selection
    pd.testing.assert_frame_equal(table.table, store.selection.individuals)


def test_a_change_of_the_model_reaches_the_table_and_its_users(store):
    store.selection.reassign(1, 0)
    table = store.individuals_table
    assert table.table.sample_set_id.tolist() == [0, 0, 0, -1, 2, 0, 2]
    assert sample_sets_of(table.table, only_selected=False)[0] == [
        0,
        1,
        2,
        3,
        4,
        5,
        10,
    ]
    store.selection.override(0, False)
    assert selected_ids(table) == [1, 2, 3, 4, 5, 6]
    colors = individual_colors(table.table, store.sample_sets_table.table)
    assert colors.index.tolist() == [
        1,
        2,
        3,
        4,
        5,
        6,
    ]


def test_the_version_follows_the_selection(store):
    table = store.individuals_table
    assert table.version == 0
    store.selection.override(0, False)
    store.selection.override(1, False)
    assert table.version == store.selection.version == 2


def test_the_version_event_comes_when_the_table_is_ready(store):
    # What follows the version (the map) must find the new table.
    table = store.individuals_table
    seen = []
    table.param.watch(
        lambda event: seen.append(selected_ids(table)), "version"
    )
    store.selection.override(0, False)
    assert seen == [[1, 2, 3, 4, 5, 6]]


def page_table(table):
    """Return the Tabulator that the page shows."""
    pane = pn.param.ParamMethod(table.__panel__)
    layout = pane._inner_layout[0]
    return layout.objects[-1]


def edit(tabulator, row, column, value):
    """Edit a cell as the browser does: patch the value, send the event."""
    # The browser sends the row within the page; Panel adds the offset.
    position = row + (tabulator.page - 1) * tabulator.page_size
    index = tabulator.value.index[position]
    # The browser can send a value of another type than the column has.
    tabulator.value[column] = tabulator.value[column].astype(object)
    before = tabulator.value.at[index, column]
    tabulator.value.at[index, column] = value
    # Panel 1.12 and later take the value from the event, not the table.
    event = TableEditEvent(
        None, column=column, row=row, value=value, old=before
    )
    tabulator._process_event(event)


def test_the_page_table_follows_a_change_in_place(store):
    tabulator = page_table(store.individuals_table)
    assert tabulator.value.selected.all()
    tabulator.page_size = 2
    tabulator.page = 2
    store.selection.override(0, False)
    assert not tabulator.value.selected.all()
    assert tabulator.page == 2  # the table was not made again


def test_the_page_table_shows_the_new_names_of_the_sets(store):
    # It joins the sample sets, which must be in step by then.
    tabulator = page_table(store.individuals_table)
    store.selection.rename_sample_set(1, "Beta")
    assert "Beta" in tabulator.value.name_sample_set.tolist()


def test_the_page_table_leaves_out_individuals_without_a_set_row(store):
    tabulator = page_table(store.individuals_table)
    assert tabulator.value.index.tolist() == [0, 1, 2, 4, 5, 6]


def test_the_map_is_drawn_again_when_the_selection_changes(store, monkeypatch):
    # The map is on the page of the controls, so it follows the table.
    # Individual 3 is in no sample set of the table: it is drawn in grey.
    geomap = GeoMap(datastore=store)
    drawn = []
    original = geomap.locations
    monkeypatch.setattr(
        geomap,
        "locations",
        lambda: drawn.append(original().index.tolist()) or original(),
    )
    _ = pn.param.ParamMethod(geomap.__panel__)
    assert len(drawn) == 1
    assert 0 in drawn[0]
    store.selection.override(0, False)
    assert len(drawn) == 2
    assert 0 not in drawn[1]


def test_a_new_sample_set_is_offered_for_reassignment(store):
    set_id = store.selection.add_sample_set("D")
    assert set_id in store.individuals_table.sample_set_to.options.values()


# ---------------------------------------------------------------------------
# The controls
# ---------------------------------------------------------------------------


def test_the_controls_wait_for_the_selection():
    table, sample_sets = make_tables()
    controls = [
        table.sample_select,
        table.population_from,
        table.sample_set_to,
        table.mod_update_button,
        table.restore_button,
    ]
    assert all(control.disabled is True for control in controls)
    table.attach(Selection(table.table, sample_sets.table))
    assert all(control.disabled is False for control in controls)


def test_the_widgets_belong_to_the_table():
    first, _ = make_tables()
    second, _ = make_tables()
    assert first.sample_select is not second.sample_select
    assert first.mod_update_button is not second.mod_update_button
    assert first.data_mod_warning is not second.data_mod_warning


def ids_of(select):
    """Return the ids a selector offers, in order."""
    return list(select.options.values())


def test_the_options_come_from_the_model(store):
    table = store.individuals_table
    assert ids_of(table.sample_select) == [-1, 0, 1, 2]
    assert table.sample_select.value == [-1, 0, 1, 2]
    assert ids_of(table.population_from) == [-1, 0, 1, 2]
    assert ids_of(table.sample_set_to) == [-1, 0, 1, 2]
    store.selection.reassign(2, 0)  # nobody is left in set 2
    assert ids_of(table.sample_select) == [-1, 0, 1]
    assert ids_of(table.sample_set_to) == [-1, 0, 1, 2]


def test_the_reassign_selectors_offer_the_sets_by_name(store):
    table = store.individuals_table
    assert table.population_from.options == {
        "Set -1": -1,
        "A": 0,
        "B": 1,
        "C": 2,
    }
    assert table.sample_set_to.options == table.population_from.options


def test_a_rename_reaches_the_reassign_selectors(store):
    table = store.individuals_table
    store.selection.rename_sample_set(1, "Renamed")
    assert table.population_from.options["Renamed"] == 1
    assert "B" not in table.population_from.options
    assert table.sample_set_to.options["Renamed"] == 1


def test_a_chosen_set_stays_chosen_when_it_is_renamed(store):
    table = store.individuals_table
    table.sample_set_to.value = 1
    seen = []
    table.sample_set_to.param.watch(seen.append, "value")
    store.selection.rename_sample_set(1, "Renamed")
    assert table.sample_set_to.value == 1
    assert len(seen) == 1  # the new label is sent to the browser


def test_reassigning_by_name_moves_the_individuals_by_id(store):
    table = store.individuals_table
    table.population_from.value = table.population_from.options["B"]
    table.sample_set_to.value = table.sample_set_to.options["C"]
    click(table.mod_update_button)
    assert store.selection.description.reassignments == {1: 2}


def test_the_sample_set_choice_offers_the_sets_by_name(store):
    table = store.individuals_table
    assert table.sample_select.options == {
        "Set -1": -1,
        "A": 0,
        "B": 1,
        "C": 2,
    }


def test_a_rename_reaches_the_sample_set_choice(store):
    table = store.individuals_table
    seen = []
    table.sample_select.param.watch(seen.append, "value")
    store.selection.rename_sample_set(1, "Renamed")
    assert table.sample_select.options["Renamed"] == 1
    assert "B" not in table.sample_select.options
    assert table.sample_select.value == [-1, 0, 1, 2]
    assert len(seen) == 1  # the new label is sent to the browser
    assert not store.selection.description.excluded_sets


def test_choosing_sample_sets_changes_the_model(store):
    table = store.individuals_table
    table.sample_select.value = [1]
    assert store.selection.description.excluded_sets == {-1, 0, 2}
    assert selected_ids(table) == [0, 2]
    assert sample_sets_of(table.table) == {1: [0, 1, 4, 5]}


def test_choosing_keeps_the_choices_of_single_individuals(store):
    store.selection.override(2, False)
    table = store.individuals_table
    table.sample_select.value = [1]
    assert selected_ids(table) == [0]
    table.sample_select.value = [-1, 0, 1, 2]
    assert selected_ids(table) == [0, 1, 3, 4, 5, 6]


def test_a_choice_in_the_model_reaches_the_list_without_answering_back(
    store,
):
    table = store.individuals_table
    store.selection.choose_sets([0])
    assert table.sample_select.value == [0]
    assert store.selection.version == 1


def reassign(table, population, sample_set_id):
    table.population_from.value = population
    table.sample_set_to.value = sample_set_id
    click(table.mod_update_button)


def test_the_reassign_button_changes_the_model(store):
    table = store.individuals_table
    reassign(table, 1, 0)
    assert store.selection.description.reassignments == {1: 0}
    data = table.table
    assert data.sample_set_id.tolist() == [0, 0, 0, -1, 2, 0, 2]
    assert data.population.tolist() == [1, 0, 1, -1, 2, 0, 2]
    assert sample_sets_of(table.table, only_selected=False) == {
        0: [0, 1, 2, 3, 4, 5, 10],
        -1: [6, 7],
        2: [8, 9],
    }
    assert table.data_mod_warning.visible is False


def test_reassigning_without_a_choice_warns(store):
    table = store.individuals_table
    click(table.mod_update_button)
    assert table.data_mod_warning.visible is True
    assert "valid population ID" in table.data_mod_warning.object
    assert store.selection.version == 0


def test_a_refused_reassignment_warns_with_the_reason(store):
    table = store.individuals_table
    table.sample_set_to.options = {"A": 0, "Unknown": 99}
    reassign(table, 1, 99)
    assert table.data_mod_warning.visible is True
    assert "Unknown sample set 99" in table.data_mod_warning.object
    assert store.selection.version == 0
    assert table.table.sample_set_id.tolist()[0] == 1


def test_a_reassignment_that_works_hides_an_earlier_warning(store):
    table = store.individuals_table
    click(table.mod_update_button)
    assert table.data_mod_warning.visible is True
    reassign(table, 1, 0)
    assert table.data_mod_warning.visible is False


def test_the_restore_button_undoes_reassignments_only(store):
    table = store.individuals_table
    store.selection.override(0, False)
    reassign(table, 1, 0)
    click(table.restore_button)
    assert store.selection.description.reassignments == {}
    assert table.table.sample_set_id.tolist() == (
        table.table.population.tolist()
    )
    assert selected_ids(table) == [1, 2, 3, 4, 5, 6]  # 0 is still off


# ---------------------------------------------------------------------------
# One selection per table; observers that fail
# ---------------------------------------------------------------------------


def test_a_table_belongs_to_one_selection(store):
    table = store.individuals_table
    table.attach(store.selection)  # the same one again is fine
    other = Selection(
        store.selection.base_individuals,
        store.selection.base_sample_sets,
    )
    with pytest.raises(ValueError, match="already shows another"):
        table.attach(other)
    assert table.selection is store.selection


def test_a_table_made_with_a_selection_is_attached_by_attach(store):
    individuals = store.selection.base_individuals.reset_index()
    table = datastore.IndividualsTable(
        table=individuals, selection=store.selection
    )
    assert table.mod_update_button.disabled is True
    table.attach(store.selection)
    assert table.mod_update_button.disabled is False
    store.selection.override(0, False)
    assert not table.table.selected[0]


def test_attaching_tells_a_table_drawn_before(store):
    individuals = store.selection.base_individuals.reset_index()
    table = datastore.IndividualsTable(table=individuals)
    seen = []
    table.param.watch(seen.append, "version")
    table.attach(store.selection)
    assert len(seen) == 1


def failing_store():
    """Return a store whose selection has an observer that fails."""
    individuals_table, sample_sets_table = make_tables()
    selection = Selection(individuals_table.table, sample_sets_table.table)

    def fail(event):
        raise RuntimeError("observer")

    selection.param.watch(fail, "version")
    sample_sets_table.attach(selection)
    individuals_table.attach(selection)
    return selection, individuals_table


def test_an_observer_that_fails_leaves_the_table_in_step():
    selection, table = failing_store()
    with pytest.raises(RuntimeError, match="observer"):
        table.sample_select.value = [1]
    assert selection.description.excluded_sets == {-1, 0, 2}
    assert selected_ids(table) == [0, 2]
    assert table.sample_select.value == [1]
    assert table.data_mod_warning.visible is False


def test_a_refusal_is_not_an_observer_error(store):
    # The model is as it was, so nothing is raised.
    table = store.individuals_table
    table.sample_set_to.options = {"A": 0, "Unknown": 99}
    reassign(table, 1, 99)
    assert store.selection.version == 0


def test_a_failing_observer_leaves_reassign_and_restore_in_step():
    selection, table = failing_store()
    with pytest.raises(RuntimeError, match="observer"):
        reassign(table, 1, 0)
    assert table.table.sample_set_id.tolist()[0] == 0
    with pytest.raises(RuntimeError, match="observer"):
        click(table.restore_button)
    assert selection.description.reassignments == {}
    assert table.table.sample_set_id.tolist()[0] == 1


# ---------------------------------------------------------------------------
# Edits of the cells
# ---------------------------------------------------------------------------


def test_a_sample_set_id_typed_in_a_cell_moves_the_individual(store):
    table = store.individuals_table
    tabulator = page_table(table)
    edit(tabulator, 0, "sample_set_id", 2)  # individual 0 was in set 1
    assert store.selection.description.assignments == {0: 2}
    assert store.selection.version == 1
    assert table.table.sample_set_id.tolist() == [2, 0, 1, -1, 2, 0, 2]
    assert tabulator.value.sample_set_id.tolist()[0] == 2
    assert table.data_mod_warning.visible is False


def test_a_tick_in_a_cell_is_a_choice_that_stays(store):
    table = store.individuals_table
    tabulator = page_table(table)
    edit(tabulator, 1, "selected", False)  # individual 1
    assert store.selection.description.overrides == {1: False}
    table.sample_select.value = [-1, 0, 1, 2]
    assert 1 not in selected_ids(table)
    table.sample_select.value = [1]
    assert 1 not in selected_ids(table)
    edit(tabulator, 1, "selected", True)
    assert store.selection.description.overrides == {1: True}


def test_the_rows_of_a_later_page_and_odd_ids_are_found(store):
    # Individual 3 has no row, so the row numbers are not the ids.
    tabulator = page_table(store.individuals_table)
    tabulator.page_size = 2
    tabulator.page = 3
    edit(tabulator, 0, "sample_set_id", 0)  # row 4 of 6: individual 5
    edit(tabulator, 1, "selected", False)  # row 5: individual 6
    assert store.selection.description.assignments == {}  # 5 is in set 0
    assert store.selection.description.overrides == {6: False}
    tabulator.page = 2
    edit(tabulator, 1, "sample_set_id", 1)  # row 3: individual 4
    assert store.selection.description.assignments == {4: 1}


def test_an_unknown_sample_set_in_a_cell_is_refused_and_shown_again(store):
    table = store.individuals_table
    tabulator = page_table(table)
    edit(tabulator, 0, "sample_set_id", 99)
    assert store.selection.version == 0
    assert "Sample set 99 has no row" in table.data_mod_warning.object
    assert table.data_mod_warning.visible is True
    assert tabulator.value.sample_set_id.tolist()[0] == 1  # as it was


def test_a_move_to_a_set_without_a_row_is_refused_and_shown_again(store):
    # Set -1 is in use (individual 3) but has no row in the sample sets
    # table; the individual would vanish from the table.
    table = store.individuals_table
    tabulator = page_table(table)
    edit(tabulator, 0, "sample_set_id", -1)
    assert store.selection.version == 0
    assert store.selection.description.assignments == {}
    assert "no row in the sample sets table" in table.data_mod_warning.object
    assert tabulator.value.sample_set_id.tolist()[0] == 1
    assert 0 in tabulator.value.index


@pytest.mark.parametrize("value", [1.5, float("nan"), "x", float("inf")])
def test_a_value_that_is_not_a_set_id_is_refused(store, value):
    table = store.individuals_table
    tabulator = page_table(table)
    edit(tabulator, 0, "sample_set_id", value)
    assert store.selection.version == 0
    assert "whole number" in table.data_mod_warning.object
    assert tabulator.value.sample_set_id.tolist()[0] == 1


def test_an_edit_without_a_value_does_not_reach_the_handlers(store):
    # Panel 1.12 and later drop an edit event whose value is None before
    # any `on_edit` callback is called, ours included. The selection would
    # stay as it was also if our handler refused the value, so a callback
    # that is added here shows that none is called.
    table = store.individuals_table
    tabulator = page_table(table)
    calls = []
    tabulator.on_edit(calls.append)
    edit(tabulator, 0, "sample_set_id", None)
    assert calls == []
    assert store.selection.version == 0
    assert store.selection.description.assignments == {}
    # The same callback is called for an edit that has a value.
    edit(tabulator, 0, "sample_set_id", 2)
    assert len(calls) == 1


def test_a_value_that_is_not_a_tick_is_refused(store):
    table = store.individuals_table
    tabulator = page_table(table)
    edit(tabulator, 0, "selected", "maybe")
    assert store.selection.version == 0
    assert "tick" in table.data_mod_warning.object
    assert tabulator.value.selected.all()


def test_the_browser_sends_numpy_values(store):
    # Panel hands over the numpy types of the column it patched.
    tabulator = page_table(store.individuals_table)
    edit(tabulator, 0, "sample_set_id", np.int64(2))
    edit(tabulator, 1, "selected", np.False_)
    assert store.selection.description.assignments == {0: 2}
    assert store.selection.description.overrides == {1: False}


def test_a_tick_may_come_as_text(store):
    tabulator = page_table(store.individuals_table)
    edit(tabulator, 0, "selected", "false")
    assert store.selection.description.overrides == {0: False}


def test_a_column_that_is_read_only_is_refused(store):
    table = store.individuals_table
    tabulator = page_table(table)
    edit(tabulator, 0, "population", 2)
    assert store.selection.version == 0
    assert "read-only" in table.data_mod_warning.object
    assert tabulator.value.population.tolist()[0] == 1


def test_an_edit_that_changes_nothing_shows_the_model_again(store):
    tabulator = page_table(store.individuals_table)
    edit(tabulator, 0, "sample_set_id", "1.0")  # it is in set 1 already
    assert store.selection.version == 0
    assert tabulator.value.sample_set_id.tolist()[0] == 1


def test_a_good_edit_hides_the_warning_of_a_bad_one(store):
    table = store.individuals_table
    tabulator = page_table(table)
    edit(tabulator, 0, "sample_set_id", 99)
    assert table.data_mod_warning.visible is True
    edit(tabulator, 0, "sample_set_id", 2)
    assert table.data_mod_warning.visible is False


def test_the_warning_is_also_above_the_table(store):
    layout = pn.param.ParamMethod(
        store.individuals_table.__panel__
    )._inner_layout[0]
    assert store.individuals_table.data_mod_warning in layout.objects


def test_the_table_cannot_be_edited_before_it_is_attached():
    table, sample_sets = make_tables()
    tabulator = table._tabulator()
    assert tabulator.disabled is True
    table.attach(Selection(table.table, sample_sets.table))
    assert tabulator.disabled is False


def test_clear_manual_choices_forgets_the_ticks_only(store):
    table = store.individuals_table
    store.selection.override(0, False)
    store.selection.assign(1, 2)
    click(table.clear_overrides_button)
    assert store.selection.description.overrides == {}
    assert store.selection.description.assignments == {1: 2}
    assert 0 in selected_ids(table)


def test_a_failing_observer_after_a_cell_edit_leaves_the_table_in_step():
    selection, table = failing_store()
    tabulator = page_table(table)
    with pytest.raises(RuntimeError, match="observer"):
        edit(tabulator, 0, "sample_set_id", 2)
    assert selection.description.assignments == {0: 2}
    assert tabulator.value.sample_set_id.tolist()[0] == 2


def test_sets_with_the_same_name_are_refused():
    # Names label the sets everywhere, so the data must not repeat one.
    individuals_table, sample_sets_table = make_tables(names=("A", "A", "C"))
    with pytest.raises(ValueError, match="different names"):
        datastore.DataStore(
            tsm=None,
            individuals_table=individuals_table,
            sample_sets_table=sample_sets_table,
        )
