"""Tests of the sample sets table as a view of the `Selection` model."""

import pandas as pd
import panel as pn
import pytest
from panel.models.tabulator import TableEditEvent

from tseda import config, datastore
from tseda.selection_model import Selection


def make_store(ids=(0, 1, 2)):
    """Return a `DataStore` over sample sets with the given ids."""
    individuals = pd.DataFrame(
        {
            "id": range(7),
            "nodes": [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10], []],
            "population": [ids[1], ids[0], ids[1], -1, ids[2], ids[0], ids[2]],
            "sample_set_id": [
                ids[1],
                ids[0],
                ids[1],
                -1,
                ids[2],
                ids[0],
                ids[2],
            ],
            "selected": [True] * 7,
            "longitude": [None] * 7,
            "latitude": [None] * 7,
            "name": [f"ind{i}" for i in range(7)],
        }
    )
    sample_sets = pd.DataFrame(
        {
            "sample_set_id": list(ids),
            "name": ["A", "B", "C"],
            "color": ["#aa0000", "#00aa00", "#0000aa"],
            "predefined": [True, True, True],
        }
    )
    sample_sets_table = datastore.SampleSetsTable(table=sample_sets)
    individuals_table = datastore.IndividualsTable(
        table=individuals, sample_sets_table=sample_sets_table
    )
    return datastore.DataStore(
        tsm=None,
        individuals_table=individuals_table,
        sample_sets_table=sample_sets_table,
    )


@pytest.fixture
def store():
    """Return a `DataStore` over three sample sets and seven individuals."""
    return make_store()


def create(table, name):
    """Type a name and click the Create button."""
    table.create_sample_set_textinput = name
    table.create_sample_set_button.param.trigger("value")


def edit(tabulator, row, column, value):
    """Edit a cell as the browser does: patch the value, send the event."""
    # The browser sends the row within the page; Panel adds the offset.
    position = row + (tabulator.page - 1) * tabulator.page_size
    index = tabulator.value.index[position]
    before = tabulator.value.at[index, column]
    tabulator.value.at[index, column] = value
    # Panel 1.12 and later take the value from the event, not the table.
    event = TableEditEvent(
        None, column=column, row=row, value=value, old=before
    )
    tabulator._process_event(event)


def test_the_table_shows_the_sample_sets_of_the_selection(store):
    table = store.sample_sets_table
    assert table.selection is store.selection
    pd.testing.assert_frame_equal(table.table, store.selection.sample_sets)


def test_a_new_set_gets_the_next_id_and_the_first_unused_colour(store):
    table = store.sample_sets_table
    create(table, "D")
    row = table.table.loc[3]
    assert (row["name"], row["color"], row["predefined"]) == (
        "D",
        config.COLORS[0],
        False,
    )
    assert store.selection.description.added_sets == {
        3: ("D", config.COLORS[0])
    }
    assert store.selection.version == 1
    assert table.table.name[3] == "D"
    assert table.create_sample_set_textinput is None
    assert not table.sample_set_warning.visible


def test_a_second_set_gets_the_next_colour(store):
    table = store.sample_sets_table
    create(table, "D")
    create(table, "E")
    assert table.table.color[4] == config.COLORS[1]


def test_a_taken_or_blank_name_is_refused_with_a_message(store):
    table = store.sample_sets_table
    for name, word in (("A", "in use"), ("  ", "empty"), (None, "empty")):
        table.sample_set_warning.visible = False
        create(table, name)
        assert table.sample_set_warning.visible
        assert word in table.sample_set_warning.object.lower()
    assert len(table.table) == 3
    assert store.selection.version == 0


def test_a_good_name_hides_an_earlier_warning(store):
    table = store.sample_sets_table
    create(table, "A")
    create(table, "D")
    assert not table.sample_set_warning.visible


def test_the_set_exists_when_others_react_to_the_button(store):
    # The individuals table refreshes on the button, like this observer.
    table = store.sample_sets_table
    seen = []
    table.create_sample_set_button.param.watch(
        lambda event: seen.append(table.table.index.tolist()), "value"
    )
    create(table, "D")
    assert seen == [[0, 1, 2, 3]]


def test_the_individuals_table_offers_the_new_set(store):
    create(store.sample_sets_table, "D")
    assert 3 in store.individuals_table.sample_set_to.options.values()


def test_a_rename_in_the_table_goes_to_the_model(store):
    table = store.sample_sets_table
    edit(table._tabulator(), 1, "name", "Beta")
    assert store.selection.description.renamed == {1: "Beta"}
    assert store.selection.version == 1
    assert table.table.name.tolist() == ["A", "Beta", "C"]
    assert table.table.color[1] == "#00aa00"


def test_a_recolour_in_the_table_goes_to_the_model(store):
    table = store.sample_sets_table
    edit(table._tabulator(), 2, "color", "#123456")
    assert store.selection.description.recolored == {2: "#123456"}
    assert table.table.color[2] == "#123456"


def test_a_taken_name_is_refused_and_the_cell_goes_back(store):
    table = store.sample_sets_table
    tabulator = table._tabulator()
    edit(tabulator, 1, "name", "A")
    assert table.sample_set_warning.visible
    assert store.selection.version == 0
    assert table.table.name.tolist() == ["A", "B", "C"]
    assert list(tabulator.value.name) == ["A", "B", "C"]


def test_predefined_cannot_be_edited(store):
    table = store.sample_sets_table
    tabulator = table._tabulator()
    assert table.editors["predefined"] is None
    edit(tabulator, 0, "predefined", False)
    assert table.table.predefined.tolist() == [True, True, True]
    assert store.selection.version == 0


def test_an_edit_on_a_later_page_changes_the_right_set(store):
    table = store.sample_sets_table
    for i in range(8):
        create(table, f"new{i}")  # ids 3 to 10, in all 11 sets
    tabulator = table._tabulator()
    tabulator.page = 2
    edit(tabulator, 0, "name", "tenth")  # the row at position 10
    assert store.selection.description.renamed == {10: "tenth"}


def test_two_tables_of_the_same_sets_stay_in_step(store):
    table = store.sample_sets_table
    first = table._tabulator()
    second = table._tabulator()
    edit(first, 0, "name", "Alpha")
    assert list(second.value.name) == ["Alpha", "B", "C"]
    create(table, "D")
    assert list(first.value.name) == ["Alpha", "B", "C", "D"]
    assert list(second.value.name) == ["Alpha", "B", "C", "D"]


def test_a_change_made_in_the_model_reaches_the_table(store):
    table = store.sample_sets_table
    tabulator = table._tabulator()
    store.selection.add_sample_set("D")
    assert list(tabulator.value.name) == ["A", "B", "C", "D"]
    store.selection.remove_sample_set(3)
    assert list(tabulator.value.name) == ["A", "B", "C"]
    store.selection.rename_sample_set(0, "Z")
    assert table.table.name[0] == "Z"
    assert tabulator.value.name.tolist() == ["Z", "B", "C"]


def test_a_table_without_a_selection_cannot_be_edited():
    table = datastore.SampleSetsTable(
        table=pd.DataFrame(
            {
                "sample_set_id": [0],
                "name": ["A"],
                "color": ["#aa0000"],
                "predefined": [True],
            }
        )
    )
    assert table.create_sample_set_button.disabled is True
    assert table.create_sample_set_input.disabled is True
    assert table._tabulator().disabled is True
    create(table, "D")
    assert table.table.index.tolist() == [0]


def test_an_attached_table_can_be_edited(store):
    table = store.sample_sets_table
    assert table.create_sample_set_button.disabled is False
    assert table.create_sample_set_input.disabled is False
    assert table._tabulator().disabled is False


def test_a_table_with_sets_that_are_not_predefined_is_refused():
    store = make_store()
    sample_sets = store.sample_sets_table.table.reset_index()
    sample_sets.loc[2, "predefined"] = False
    table = datastore.SampleSetsTable(table=sample_sets)
    with pytest.raises(ValueError, match="not predefined"):
        datastore.DataStore(
            tsm=None,
            individuals_table=store.individuals_table,
            sample_sets_table=table,
        )


def test_a_name_with_spaces_is_shown_as_the_model_holds_it(store):
    table = store.sample_sets_table
    tabulator = table._tabulator()
    edit(tabulator, 0, "name", " A ")
    assert store.selection.version == 0
    assert list(tabulator.value.name) == ["A", "B", "C"]
    assert not table.sample_set_warning.visible


def test_the_name_typed_in_the_input_is_known_before_it_is_committed(store):
    # The browser sends `value_input` at every key stroke but `value` only
    # when the input is left, which can be after the button is handled.
    table = store.sample_sets_table
    table.create_sample_set_input.value_input = "typed"
    table.create_sample_set_button.param.trigger("value")
    assert store.selection.description.added_sets[3][0] == "typed"
    assert table.create_sample_set_input.value_input == ""


def test_a_typed_name_is_not_sent_back_to_the_input(store):
    # Writing `value` back would overwrite what the user typed while the
    # key stroke travelled to the server and back.
    table = store.sample_sets_table
    sent_back = []
    table.create_sample_set_input.param.watch(
        lambda event: sent_back.append(event.name), ["value"]
    )
    table.create_sample_set_input.value_input = "t"
    table.create_sample_set_input.value_input = "ty"
    assert table.create_sample_set_textinput == "ty"
    assert sent_back == []


def test_the_input_is_emptied_when_the_name_is_cleared(store):
    table = store.sample_sets_table
    table.create_sample_set_input.value_input = "typed"
    table.create_sample_set_textinput = None
    assert table.create_sample_set_input.value == ""
    assert table.create_sample_set_input.value_input == ""


def test_the_quick_view_shows_the_warning(store):
    table = store.sample_sets_table
    card = table.sidebar_table()
    assert table.sample_set_warning in card[0]


def fail_with_value_error(event):
    raise ValueError("observer failed")


def test_an_observer_that_fails_after_a_create_is_not_a_refusal(store):
    table = store.sample_sets_table
    store.selection.param.watch(fail_with_value_error, "version")
    with pytest.raises(ValueError, match="observer failed"):
        create(table, "D")
    assert store.selection.description.added_sets[3][0] == "D"
    assert not table.sample_set_warning.visible
    assert table.create_sample_set_textinput is None
    assert table.table.index.tolist() == [0, 1, 2, 3]


def test_an_observer_that_fails_after_an_edit_is_not_a_refusal(store):
    table = store.sample_sets_table
    tabulator = table._tabulator()
    store.selection.param.watch(fail_with_value_error, "version")
    with pytest.raises(ValueError, match="observer failed"):
        edit(tabulator, 1, "name", "Beta")
    assert not table.sample_set_warning.visible
    assert list(tabulator.value.name) == ["A", "Beta", "C"]


def test_a_refused_create_keeps_the_name_for_another_try(store):
    table = store.sample_sets_table
    create(table, "A")
    assert table.create_sample_set_textinput == "A"


def test_the_input_starts_with_the_name_of_the_parameter():
    table = datastore.SampleSetsTable(
        table=pd.DataFrame(
            {
                "sample_set_id": [0],
                "name": ["A"],
                "color": ["#aa0000"],
                "predefined": [True],
            }
        ),
        create_sample_set_textinput="preset",
    )
    assert table.create_sample_set_input.value == "preset"


def test_a_name_set_from_code_is_shown_in_the_input(store):
    table = store.sample_sets_table
    table.create_sample_set_textinput = "preset"
    assert table.create_sample_set_input.value == "preset"
    assert table.create_sample_set_input.value_input == "preset"
    table.create_sample_set_button.param.trigger("value")
    assert store.selection.description.added_sets[3][0] == "preset"
    assert table.create_sample_set_input.value_input == ""


def test_an_observer_that_fails_with_another_error_leaves_the_table_current(
    store,
):
    def fail(event):
        raise RuntimeError("observer failed")

    # An observer that is registered before the table is attached stops the
    # dispatch before the table's own watcher of `version` runs.
    table = datastore.SampleSetsTable(
        table=store.selection.base_sample_sets.reset_index()
    )
    selection = Selection(
        store.selection.base_individuals,
        store.selection.base_sample_sets,
        palette=config.COLORS,
    )
    selection.param.watch(fail, "version")
    table.attach(selection)
    with pytest.raises(RuntimeError, match="observer failed"):
        create(table, "D")
    assert selection.version == 1
    assert table.table.index.tolist() == [0, 1, 2, 3]
    assert table.create_sample_set_textinput is None
    assert table.sample_set_warning.visible is False


def test_a_name_given_to_the_constructor_is_cleared_after_a_create():
    store = make_store()
    sample_sets = store.sample_sets_table.table.reset_index()
    table = datastore.SampleSetsTable(
        table=sample_sets, create_sample_set_textinput="D"
    )
    individuals_table = datastore.IndividualsTable(
        table=store.selection.base_individuals.reset_index(),
        sample_sets_table=table,
    )
    other = datastore.DataStore(
        tsm=None,
        individuals_table=individuals_table,
        sample_sets_table=table,
    )
    create_now = table.create_sample_set_button.param.trigger
    create_now("value")
    assert other.selection.description.added_sets[3][0] == "D"
    assert table.create_sample_set_input.value == ""
    assert table.create_sample_set_input.value_input == ""


def test_a_tabulator_made_before_the_table_is_attached_becomes_editable():
    store = make_store()
    sample_sets = store.selection.base_sample_sets.reset_index()
    table = datastore.SampleSetsTable(table=sample_sets)
    tabulator = table._tabulator()
    assert tabulator.disabled is True
    table.attach(store.selection)
    assert tabulator.disabled is False
    assert table._tabulator().disabled is False


def test_a_table_belongs_to_one_selection(store):
    table = store.sample_sets_table
    table.attach(store.selection)  # the same one again is fine
    other = Selection(
        store.selection.base_individuals,
        store.selection.base_sample_sets,
        palette=config.COLORS,
    )
    with pytest.raises(ValueError, match="already shows another"):
        table.attach(other)
    assert table.selection is store.selection


def test_a_table_made_with_a_selection_is_enabled_by_attach(store):
    sample_sets = store.selection.base_sample_sets.reset_index()
    table = datastore.SampleSetsTable(
        table=sample_sets, selection=store.selection
    )
    assert table.create_sample_set_button.disabled is True
    table.attach(store.selection)
    assert table.create_sample_set_button.disabled is False
    assert table.create_sample_set_input.disabled is False
    store.selection.add_sample_set("Z")
    assert isinstance(table.table, pd.DataFrame)
    assert "Z" in table.table["name"].tolist()
    table.attach(store.selection)  # again: no second watcher
    other = Selection(
        store.selection.base_individuals,
        store.selection.base_sample_sets,
        palette=config.COLORS,
    )
    with pytest.raises(ValueError, match="already shows another"):
        table.attach(other)


def remove(table, sample_set_id):
    """Choose a sample set in the select and click Remove."""
    table.remove_sample_set_select.value = sample_set_id
    table.remove_sample_set_button.param.trigger("value")


def test_the_removal_controls_are_disabled_until_attached():
    store = make_store()
    sample_sets = store.selection.base_sample_sets.reset_index()
    table = datastore.SampleSetsTable(table=sample_sets)
    assert table.remove_sample_set_select.disabled is True
    assert table.remove_sample_set_button.disabled is True


def test_only_added_sets_can_be_chosen_for_removal(store):
    table = store.sample_sets_table
    select = table.remove_sample_set_select
    assert select.options == {}
    assert select.disabled is True
    assert table.remove_sample_set_button.disabled is True
    create(table, "D")
    assert select.options == {"Choose a set": None, "D (3)": 3}
    assert select.disabled is False
    assert select.value is None
    assert table.remove_sample_set_button.disabled is True
    select.value = 3
    assert table.remove_sample_set_button.disabled is False


def test_the_options_follow_the_model_and_keep_the_choice(store):
    table = store.sample_sets_table
    select = table.remove_sample_set_select
    store.selection.add_sample_set("D")
    store.selection.add_sample_set("E")
    select.value = 4
    store.selection.rename_sample_set(3, "Delta")
    assert select.options == {
        "Choose a set": None,
        "Delta (3)": 3,
        "E (4)": 4,
    }
    assert select.value == 4
    store.selection.remove_sample_set(4)  # not through the table
    assert select.options == {"Choose a set": None, "Delta (3)": 3}
    assert select.value is None
    assert table.remove_sample_set_button.disabled is True


def test_remove_takes_the_set_and_its_choices_out_of_the_model(store):
    table = store.sample_sets_table
    selection = store.selection
    create(table, "D")
    selection.assign(0, 3)
    selection.choose_sets([0, 1, 2])  # excludes the new set
    assert selection.description.assignments == {0: 3}
    version = selection.version
    remove(table, 3)
    assert selection.version == version + 1
    assert selection.description.added_sets == {}
    assert selection.description.assignments == {}
    assert 3 not in selection.description.excluded_sets
    assert table.table.index.tolist() == [0, 1, 2]
    assert table.remove_sample_set_select.options == {}
    assert not table.sample_set_warning.visible
    # Its individual is back in the set of its population.
    assert selection.individuals.sample_set_id[0] == 1


def test_remove_reaches_the_individuals_table(store):
    create(store.sample_sets_table, "D")
    table = store.individuals_table
    assert 3 in table.sample_set_to.options.values()
    remove(store.sample_sets_table, 3)
    assert 3 not in table.sample_set_to.options.values()


def test_a_removal_that_is_refused_shows_why(store):
    table = store.sample_sets_table
    create(table, "D")
    store.selection.remove_sample_set(3)
    # A page that was not updated yet still offers the set.
    table.remove_sample_set_select.options = {"Choose a set": None, "D (3)": 3}
    table.remove_sample_set_select.value = 3
    version = store.selection.version
    table.remove_sample_set_button.param.trigger("value")
    assert store.selection.version == version
    assert table.sample_set_warning.visible is True
    assert "cannot be removed" in table.sample_set_warning.object


def test_nothing_is_removed_when_no_set_is_chosen(store):
    table = store.sample_sets_table
    create(table, "D")
    version = store.selection.version
    table.remove_sample_set_button.param.trigger("value")
    assert store.selection.version == version
    assert 3 in store.selection.description.added_sets


def test_an_observer_that_fails_after_a_removal_is_not_a_refusal(store):
    table = store.sample_sets_table
    create(table, "D")
    store.selection.param.watch(fail_with_value_error, "version")
    with pytest.raises(ValueError, match="observer failed"):
        remove(table, 3)
    assert store.selection.description.added_sets == {}
    assert not table.sample_set_warning.visible
    assert table.table.index.tolist() == [0, 1, 2]


def test_a_mounted_select_does_not_choose_a_set_by_itself(store):
    # Panel selects the first option of a select that is shown, unless
    # there is a placeholder: Remove would then remove an unchosen set.
    table = store.sample_sets_table
    create(table, "D")
    create(table, "E")
    select = table.remove_sample_set_select
    select.value = 4
    pn.Column(select).get_root()
    store.selection.remove_sample_set(4)
    assert select.value is None
    assert table.remove_sample_set_button.disabled is True
    store.selection.remove_sample_set(3)
    assert select.options == {}
    pn.Column(select).get_root()  # shown while it has no options
    create(table, "F")  # the first set to appear again
    assert select.value is None
    assert table.remove_sample_set_button.disabled is True
    pn.Column(select).get_root()
    assert select.value is None
