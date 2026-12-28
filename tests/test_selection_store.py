"""Tests for the named configurations saved next to the data file."""

import json
import os
import stat

import pytest

from tseda.selection import SelectionDescription
from tseda.selection_store import (
    SCHEMA_VERSION,
    ConfigStore,
    ConfigStoreError,
    FileInfo,
    description_from_json,
    description_to_json,
    file_notes,
    fit,
)

FULL = SelectionDescription(
    excluded_sets=[7, 1],
    reassignments={2: 7},
    assignments={10: 7, 11: 0},
    overrides={12: False, 13: True},
    added_sets={7: ("mine", "#112233")},
    renamed={0: "Utah", 7: "Mine"},
    recolored={1: "red"},
)
INFO = FileInfo("data.tseda", 12, 3, 1000.0)


@pytest.fixture
def store(tmp_path):
    return ConfigStore(tmp_path / "data.tseda")


# The JSON form of a description.


def test_a_description_survives_json_text():
    text = json.dumps(description_to_json(FULL))
    assert description_from_json(json.loads(text)) == FULL


def test_the_json_form_has_text_keys_and_sorted_sets():
    data = description_to_json(FULL)
    assert data["excluded_sets"] == [1, 7]
    assert data["assignments"] == {"10": 7, "11": 0}
    assert data["added_sets"] == {"7": ["mine", "#112233"]}


def test_a_description_without_parts_is_empty():
    assert description_from_json({}) == SelectionDescription()


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ([], "must be an object"),
        ({"unknown": 1}, "Unknown parts: unknown"),
        ({"excluded_sets": [1, "2"]}, "list of integers"),
        ({"excluded_sets": [True]}, "list of integers"),
        ({"assignments": {"a": 1}}, "not an integer"),
        ({"assignments": {"1": "x"}}, "not a int"),
        ({"assignments": {"1": True}}, "not a int"),
        ({"overrides": {"1": 1}}, "not a bool"),
        ({"renamed": {"1": 5}}, "not a str"),
        ({"added_sets": {"1": ["name"]}}, "name and a colour"),
        ({"added_sets": {"1": ["name", 3]}}, "name and a colour"),
        ({"added_sets": []}, "must be an object"),
    ],
)
def test_a_description_that_was_edited_wrongly_is_refused(data, message):
    with pytest.raises(ConfigStoreError, match=message):
        description_from_json(data)


# The store.


def test_a_store_without_a_sidecar_is_empty_and_writes_nothing(
    store, tmp_path
):
    assert store.names() == []
    assert store.last_used() is None
    assert list(tmp_path.iterdir()) == []


def test_the_sidecar_is_next_to_the_data_file(store, tmp_path):
    store.save("a", FULL)
    assert store.sidecar == tmp_path / "data.tseda.configs.json"
    assert store.sidecar.exists()


def test_a_saved_configuration_is_loaded_as_it_was(store):
    store.save("a", FULL, INFO)
    saved = store.load("a")
    assert saved.name == "a"
    assert saved.description == FULL
    assert saved.file == INFO
    assert saved.saved.endswith("+00:00")


def test_the_file_info_is_optional(store):
    store.save("a", FULL)
    assert store.load("a").file is None


def test_a_new_store_object_sees_what_another_saved(store):
    store.save("a", FULL)
    assert ConfigStore(
        store.sidecar.with_suffix("").with_suffix("")
    ).names() == ["a"]


def test_names_are_in_order_of_saving_and_a_replaced_one_keeps_its_place(
    store,
):
    store.save("b", SelectionDescription())
    store.save("a", SelectionDescription())
    store.save("b", FULL)
    assert store.names() == ["b", "a"]
    assert store.load("b").description == FULL


def test_surrounding_space_is_removed_from_a_name(store):
    store.save("  a  ", FULL)
    assert store.names() == ["a"]


@pytest.mark.parametrize("name", ["", "   "])
def test_an_empty_name_is_refused_and_nothing_is_written(store, name):
    with pytest.raises(ConfigStoreError, match="Give the configuration"):
        store.save(name, FULL)
    assert not store.sidecar.exists()


def test_the_last_saved_is_the_last_used(store):
    store.save("a", FULL)
    store.save("b", FULL)
    assert store.last_used() == "b"


def test_use_changes_the_last_used_and_load_does_not(store):
    store.save("a", FULL)
    store.save("b", FULL)
    store.load("a")
    assert store.last_used() == "b"
    store.use("a")
    assert store.last_used() == "a"


def test_deleting_the_last_used_leaves_none(store):
    store.save("a", FULL)
    store.save("b", FULL)
    store.delete("b")
    assert store.names() == ["a"]
    assert store.last_used() is None


@pytest.mark.parametrize("method", ["load", "use", "delete"])
def test_an_unknown_name_is_refused(store, method):
    store.save("a", FULL)
    with pytest.raises(ConfigStoreError, match="no configuration 'b'"):
        getattr(store, method)("b")


def test_a_file_that_is_not_json_is_refused_and_left_alone(store):
    store.sidecar.write_text("{not json")
    with pytest.raises(ConfigStoreError, match="not valid JSON"):
        store.names()
    with pytest.raises(ConfigStoreError, match="not valid JSON"):
        store.save("a", FULL)
    assert store.sidecar.read_text() == "{not json"


def test_another_schema_version_is_refused(store):
    store.sidecar.write_text(
        json.dumps({"schema": SCHEMA_VERSION + 1, "configs": {}})
    )
    with pytest.raises(ConfigStoreError, match="schema version"):
        store.names()


def test_a_file_that_holds_no_configurations_is_refused(store):
    store.sidecar.write_text(json.dumps([1, 2]))
    with pytest.raises(ConfigStoreError, match="does not hold"):
        store.names()


def test_an_invalid_configuration_is_refused_by_name(store):
    store.save("good", FULL)
    store.save("bad", FULL)
    data = json.loads(store.sidecar.read_text())
    data["configs"]["bad"]["description"]["overrides"] = {"1": "yes"}
    store.sidecar.write_text(json.dumps(data))
    assert store.load("good").description == FULL
    with pytest.raises(ConfigStoreError, match=r"'bad'.*not a bool"):
        store.load("bad")


def test_a_configuration_without_its_parts_is_refused(store):
    store.sidecar.write_text(
        json.dumps({"schema": SCHEMA_VERSION, "configs": {"a": {}}})
    )
    with pytest.raises(ConfigStoreError, match="'a'"):
        store.load("a")


def test_a_last_used_that_does_not_exist_is_ignored(store):
    store.sidecar.write_text(
        json.dumps({"schema": SCHEMA_VERSION, "last": "x", "configs": {}})
    )
    assert store.last_used() is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_a_folder_that_cannot_be_written_gives_an_error(tmp_path):
    folder = tmp_path / "locked"
    folder.mkdir()
    folder.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        with pytest.raises(ConfigStoreError, match="Cannot write"):
            ConfigStore(folder / "data.tseda").save("a", FULL)
    finally:
        folder.chmod(stat.S_IRWXU)


def test_a_failed_write_keeps_the_old_file_and_leaves_no_temporary(
    store, tmp_path, monkeypatch
):
    store.save("a", FULL)
    before = store.sidecar.read_text()

    def fail(source, target):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(ConfigStoreError, match="No space left"):
        store.save("b", FULL)
    assert store.sidecar.read_text() == before
    assert [p.name for p in tmp_path.iterdir()] == [store.sidecar.name]


def test_a_successful_save_leaves_only_the_sidecar(store, tmp_path):
    store.save("a", FULL)
    store.save("b", FULL)
    assert [p.name for p in tmp_path.iterdir()] == [store.sidecar.name]


# Fitting a description to the data.

INDIVIDUALS = [10, 11, 12, 13]
DATA_SETS = [0, 1, 2]


def test_a_description_that_fits_is_unchanged_and_has_no_notes():
    fitted, notes = fit(FULL, INDIVIDUALS, DATA_SETS)
    assert fitted == FULL
    assert notes == []


@pytest.mark.parametrize(
    ("description", "kept", "message"),
    [
        (
            SelectionDescription(added_sets={1: ("x", "red")}),
            "added_sets",
            "1 added sample set left out: the id is that of",
        ),
        (
            SelectionDescription(reassignments={9: 0}),
            "reassignments",
            "1 population reassignment left out",
        ),
        (
            SelectionDescription(reassignments={0: 9}),
            "reassignments",
            "1 population reassignment left out",
        ),
        (
            SelectionDescription(assignments={99: 0}),
            "assignments",
            "1 individual assignment left out",
        ),
        (
            SelectionDescription(assignments={10: 9}),
            "assignments",
            "1 individual assignment left out",
        ),
        (
            SelectionDescription(overrides={99: True}),
            "overrides",
            "1 override left out: the individual is not in the data",
        ),
        (
            SelectionDescription(excluded_sets=[9]),
            "excluded_sets",
            "1 excluded sample set left out",
        ),
        (
            SelectionDescription(renamed={9: "x"}),
            "renamed",
            "1 rename left out",
        ),
        (
            SelectionDescription(recolored={9: "x"}),
            "recolored",
            "1 recolour left out",
        ),
    ],
)
def test_each_kind_of_part_that_does_not_fit_is_dropped_and_reported(
    description, kept, message
):
    fitted, notes = fit(description, INDIVIDUALS, DATA_SETS)
    assert not getattr(fitted, kept)
    assert len(notes) == 1
    assert message in notes[0]


def test_only_the_parts_that_do_not_fit_are_dropped_and_counted():
    description = SelectionDescription(
        added_sets={5: ("mine", "blue")},
        assignments={10: 5, 11: 1, 98: 5, 99: 5},
        renamed={0: "A", 5: "B", 8: "C", 9: "D"},
    )
    fitted, notes = fit(description, INDIVIDUALS, DATA_SETS)
    assert dict(fitted.assignments) == {10: 5, 11: 1}
    assert dict(fitted.renamed) == {0: "A", 5: "B"}
    assert dict(fitted.added_sets) == {5: ("mine", "blue")}
    assert notes == [
        "2 individual assignments left out: the individual or the sample "
        "set is not in the data.",
        "2 renames left out: the sample set does not exist.",
    ]


def test_an_assignment_to_an_id_of_the_data_stays_when_the_added_set_goes():
    description = SelectionDescription(
        added_sets={1: ("x", "red")}, assignments={10: 1}
    )
    fitted, notes = fit(description, INDIVIDUALS, DATA_SETS)
    assert not fitted.added_sets
    assert dict(fitted.assignments) == {10: 1}
    assert len(notes) == 1


def test_an_assignment_to_a_set_that_is_in_neither_is_dropped():
    description = SelectionDescription(assignments={10: 6})
    fitted, _ = fit(description, INDIVIDUALS, DATA_SETS)
    assert not fitted.assignments


def test_fitting_does_not_change_the_description_it_is_given():
    description = SelectionDescription(assignments={99: 0})
    fit(description, INDIVIDUALS, DATA_SETS)
    assert dict(description.assignments) == {99: 0}


# Comparing the data.


def test_the_same_file_has_no_notes():
    assert file_notes(INFO, INFO) == []


def test_an_unknown_saved_file_has_no_notes():
    assert file_notes(None, INFO) == []


def test_every_difference_of_the_file_is_reported():
    now = FileInfo("other.tseda", 13, 4, 2000.0)
    assert file_notes(INFO, now) == [
        "Saved for the file 'data.tseda', this file is 'other.tseda'.",
        "Saved for 12 individuals, this file has 13.",
        "Saved for 3 populations, this file has 4.",
        "Saved for a sequence of length 1000, this file has 2000.",
    ]


# A sidecar that was damaged or edited by hand.


def edit_entry(store, change):
    """Save "a" and let `change` edit its entry in the sidecar."""
    store.save("a", FULL, INFO)
    data = json.loads(store.sidecar.read_text())
    change(data["configs"]["a"])
    store.sidecar.write_text(json.dumps(data))


@pytest.mark.parametrize(
    "file",
    [
        {"name": "a", "num_individuals": 1, "num_populations": 1},
        {**INFO.__dict__, "sequence_length": "1000"},
        {**INFO.__dict__, "sequence_length": True},
        {**INFO.__dict__, "sequence_length": 10**309},
        {**INFO.__dict__, "sequence_length": float("nan")},
        {**INFO.__dict__, "sequence_length": float("inf")},
        {**INFO.__dict__, "num_individuals": 1.5},
        {**INFO.__dict__, "num_populations": "3"},
        {**INFO.__dict__, "name": 3},
        {**INFO.__dict__, "extra": 1},
        [1, 2],
    ],
)
def test_file_info_of_the_wrong_type_is_refused_when_loading(store, file):
    edit_entry(store, lambda entry: entry.update(file=file))
    with pytest.raises(ConfigStoreError, match=r"'a'.*'file'"):
        store.load("a")


def test_file_info_with_an_integer_length_is_accepted(store):
    edit_entry(
        store,
        lambda entry: entry["file"].update(sequence_length=1000),
    )
    assert file_notes(store.load("a").file, INFO) == []


def test_an_entry_that_is_not_an_object_is_refused(store):
    store.save("a", FULL)
    data = json.loads(store.sidecar.read_text())
    data["configs"]["a"] = [1]
    store.sidecar.write_text(json.dumps(data))
    with pytest.raises(ConfigStoreError, match="'a'"):
        store.load("a")


def test_a_sidecar_that_is_not_text_is_refused(store):
    store.sidecar.write_bytes(b"\xff\xfe\x00{")
    with pytest.raises(ConfigStoreError, match="is not text"):
        store.names()


def test_a_sidecar_nested_too_deeply_is_refused(store):
    store.sidecar.write_text("[" * 100_000)
    with pytest.raises(ConfigStoreError, match=r"Cannot|not valid|nest"):
        store.names()


def test_an_integer_with_too_many_digits_is_refused(store):
    digits = "9" * 6000
    store.sidecar.write_text(
        f'{{"schema": {SCHEMA_VERSION}, "configs": {{}}, "last": {digits}}}'
    )
    with pytest.raises(ConfigStoreError, match="not valid JSON"):
        store.names()


@pytest.mark.parametrize("last", [[], {}, 3, True])
def test_a_last_used_that_is_not_a_name_is_refused(store, last):
    store.sidecar.write_text(
        json.dumps({"schema": SCHEMA_VERSION, "configs": {}, "last": last})
    )
    with pytest.raises(ConfigStoreError, match="not a name"):
        store.last_used()


def test_a_long_data_file_name_can_still_be_saved(tmp_path):
    name = "x" * 230 + ".tseda"
    store = ConfigStore(tmp_path / name)
    store.save("a", FULL)
    store.save("a", FULL)
    assert store.names() == ["a"]
    assert [p.name for p in tmp_path.iterdir()] == [store.sidecar.name]


@pytest.mark.parametrize(
    ("huge", "message"),
    [
        (SelectionDescription(assignments={1: 10**5000}), "Cannot write"),
        (SelectionDescription(overrides={10**5000: True}), "cannot be saved"),
    ],
)
def test_a_value_that_cannot_be_written_is_an_error_and_leaves_no_file(
    store, tmp_path, huge, message
):
    store.save("a", FULL)
    before = store.sidecar.read_text()
    with pytest.raises(ConfigStoreError, match=message):
        store.save("b", huge)
    assert store.sidecar.read_text() == before
    assert [p.name for p in tmp_path.iterdir()] == [store.sidecar.name]
