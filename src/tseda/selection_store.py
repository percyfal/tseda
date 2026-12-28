"""Named configurations of the selection, saved in a file next to the data.

A configuration is a `SelectionDescription` (the sample sets the user made,
their names and colours, and the individuals assigned to them) with a name.
`ConfigStore` keeps several of them in one JSON file, the sidecar of the
data file, so that the choices can be loaded again when the file is opened.
The data file itself is never written.

The sidecar is read from disk at every call and written by replacing the
whole file, so a crash never leaves half a file, and two sessions on the
same data see each other's saves (the last save wins).

A saved configuration may not fit the data it is loaded for: `fit` drops
what refers to individuals or sample sets that are not in the data and
says what it dropped, and `file_notes` compares the data with the file the
configuration was saved for.

The module does no plotting and imports no application, plot or widget
code.
"""

import dataclasses
import datetime
import json
import math
import os
import pathlib
import tempfile
from collections.abc import Iterable, Mapping
from typing import Any

from tseda.selection import SelectionDescription

SCHEMA_VERSION = 1
SIDECAR_SUFFIX = ".configs.json"


class ConfigStoreError(ValueError):
    """A configuration cannot be saved, read or found."""


@dataclasses.dataclass(frozen=True)
class FileInfo:
    """What identifies the data a configuration was saved for.

    This is not a fingerprint of the tree sequence: it only tells when a
    configuration is probably loaded for another file.

    Attributes:
        name: Name of the data file, without the folder.
        num_individuals: Number of individuals in the data.
        num_populations: Number of populations in the data.
        sequence_length: Length of the sequence.
    """

    name: str
    num_individuals: int
    num_populations: int
    sequence_length: float


@dataclasses.dataclass(frozen=True)
class SavedConfig:
    """A configuration as it was saved.

    Attributes:
        name: Name of the configuration.
        description: The choices.
        file: What the data looked like when it was saved, or `None` if
            that was not given.
        saved: When it was saved, as an ISO 8601 text in UTC.
    """

    name: str
    description: SelectionDescription
    file: FileInfo | None
    saved: str


def description_to_json(description: SelectionDescription) -> dict[str, Any]:
    """Turn a description into data that `json.dumps` accepts.

    JSON has no sets and its keys are text, so the sets become sorted lists
    and the integer keys of the mappings become text. `description_from_json`
    reverses this.

    Args:
        description: The choices to convert.

    Returns:
        A dictionary of plain lists, dictionaries, texts, numbers and
        booleans.

    Examples:
        >>> description = SelectionDescription(
        ...     excluded_sets=[2, 0], added_sets={5: ("mine", "blue")}
        ... )
        >>> data = description_to_json(description)
        >>> data["excluded_sets"], data["added_sets"]
        ([0, 2], {'5': ['mine', 'blue']})
    """
    return {
        "excluded_sets": sorted(description.excluded_sets),
        "reassignments": _text_keys(description.reassignments),
        "assignments": _text_keys(description.assignments),
        "overrides": _text_keys(description.overrides),
        "added_sets": {
            str(key): [name, color]
            for key, (name, color) in sorted(description.added_sets.items())
        },
        "renamed": _text_keys(description.renamed),
        "recolored": _text_keys(description.recolored),
    }


def _text_keys(mapping: Mapping[int, Any]) -> dict[str, Any]:
    """Return the mapping with its keys as text, in order of the keys."""
    return {str(key): value for key, value in sorted(mapping.items())}


def description_from_json(data: Any) -> SelectionDescription:
    """Make a description from the data of `description_to_json`.

    Missing parts are empty, so a file with only some of the parts is
    accepted. The types are checked, because the file may have been edited
    by hand.

    Args:
        data: A dictionary as made by `description_to_json`.

    Returns:
        The description.

    Raises:
        ConfigStoreError: If `data` is not a dictionary, has an unknown
            part, or a part has the wrong type.

    Examples:
        >>> description = SelectionDescription(overrides={3: False})
        >>> data = description_to_json(description)
        >>> description_from_json(data) == description
        True
    """
    if not isinstance(data, dict):
        raise ConfigStoreError("A description must be an object.")
    known = {field.name for field in dataclasses.fields(SelectionDescription)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigStoreError(f"Unknown parts: {', '.join(unknown)}.")
    return SelectionDescription(
        excluded_sets=_ints(data.get("excluded_sets", []), "excluded_sets"),
        reassignments=_int_map(data, "reassignments", int),
        assignments=_int_map(data, "assignments", int),
        overrides=_int_map(data, "overrides", bool),
        added_sets=_added_sets(data.get("added_sets", {})),
        renamed=_int_map(data, "renamed", str),
        recolored=_int_map(data, "recolored", str),
    )


def _is_int(value: Any) -> bool:
    """Tell whether `value` is an integer (a boolean is not)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _ints(values: Any, part: str) -> list[int]:
    """Return a list of integers, or raise `ConfigStoreError`."""
    if not isinstance(values, list) or not all(map(_is_int, values)):
        raise ConfigStoreError(f"'{part}' must be a list of integers.")
    return values


def _key(text: Any, part: str) -> int:
    """Return an integer key from its text, or raise `ConfigStoreError`."""
    try:
        return int(text)
    except (TypeError, ValueError):
        raise ConfigStoreError(
            f"'{part}' has the key {text!r}, which is not an integer."
        ) from None


def _int_map(data: dict, part: str, kind: type) -> dict[int, Any]:
    """Return the mapping of `part` with integer keys and values of `kind`."""
    mapping = data.get(part, {})
    if not isinstance(mapping, dict):
        raise ConfigStoreError(f"'{part}' must be an object.")
    result = {}
    for key, value in mapping.items():
        good = _is_int(value) if kind is int else isinstance(value, kind)
        if not good:
            raise ConfigStoreError(
                f"'{part}' has the value {value!r} for {key}, "
                f"which is not a {kind.__name__}."
            )
        result[_key(key, part)] = value
    return result


def _added_sets(mapping: Any) -> dict[int, tuple[str, str]]:
    """Return the added sample sets, or raise `ConfigStoreError`."""
    if not isinstance(mapping, dict):
        raise ConfigStoreError("'added_sets' must be an object.")
    result = {}
    for key, value in mapping.items():
        pair = (
            isinstance(value, list)
            and len(value) == 2
            and all(isinstance(item, str) for item in value)
        )
        if not pair:
            raise ConfigStoreError(
                f"'added_sets' must give a name and a colour for {key}."
            )
        result[_key(key, "added_sets")] = (value[0], value[1])
    return result


def fit(
    description: SelectionDescription,
    individual_ids: Iterable[int],
    data_sample_set_ids: Iterable[int],
) -> tuple[SelectionDescription, list[str]]:
    """Drop what a saved description has that is not in the data.

    The sample sets of the data are the populations, so their ids are the
    population ids. An added sample set with the id of one of them is
    dropped (the data wins), and then the added sets are known too.

    Args:
        description: The saved choices.
        individual_ids: Ids of the individuals in the data.
        data_sample_set_ids: Ids of the sample sets of the data.

    Returns:
        The description with only the parts that fit the data, and one
        message per kind of part that lost something, with the count.
        The messages are empty if everything fits.

    Examples:
        >>> saved = SelectionDescription(
        ...     added_sets={5: ("mine", "blue")},
        ...     assignments={1: 5, 2: 5, 99: 5},
        ...     renamed={7: "x"},
        ... )
        >>> fitted, notes = fit(saved, [1, 2, 3], [0, 1])
        >>> sorted(fitted.assignments), dict(fitted.renamed)
        ([1, 2], {})
        >>> for note in notes:
        ...     print(note)
        1 individual assignment left out: the individual or the sample set \
is not in the data.
        1 rename left out: the sample set does not exist.
    """
    individuals = {int(i) for i in individual_ids}
    in_data = {int(i) for i in data_sample_set_ids}
    notes: list[str] = []

    def count(kept: int, total: int, what: str, reason: str) -> None:
        left_out = total - kept
        if left_out:
            plural = "" if left_out == 1 else "s"
            notes.append(f"{left_out} {what}{plural} left out: {reason}.")

    added = {
        key: value
        for key, value in description.added_sets.items()
        if key not in in_data
    }
    count(
        len(added),
        len(description.added_sets),
        "added sample set",
        "the id is that of a sample set of the data",
    )
    known = in_data | set(added)

    def keep(mapping: Mapping[int, Any], valid: set[int]) -> dict[int, Any]:
        return {k: v for k, v in mapping.items() if k in valid}

    reassignments = {
        k: v
        for k, v in description.reassignments.items()
        if k in in_data and v in known
    }
    count(
        len(reassignments),
        len(description.reassignments),
        "population reassignment",
        "the population or the sample set is not in the data",
    )
    assignments = {
        k: v
        for k, v in description.assignments.items()
        if k in individuals and v in known
    }
    count(
        len(assignments),
        len(description.assignments),
        "individual assignment",
        "the individual or the sample set is not in the data",
    )
    overrides = keep(description.overrides, individuals)
    count(
        len(overrides),
        len(description.overrides),
        "override",
        "the individual is not in the data",
    )
    excluded = description.excluded_sets & known
    count(
        len(excluded),
        len(description.excluded_sets),
        "excluded sample set",
        "it does not exist",
    )
    renamed = keep(description.renamed, known)
    count(
        len(renamed),
        len(description.renamed),
        "rename",
        "the sample set does not exist",
    )
    recolored = keep(description.recolored, known)
    count(
        len(recolored),
        len(description.recolored),
        "recolour",
        "the sample set does not exist",
    )
    fitted = SelectionDescription(
        excluded_sets=excluded,
        reassignments=reassignments,
        assignments=assignments,
        overrides=overrides,
        added_sets=added,
        renamed=renamed,
        recolored=recolored,
    )
    return fitted, notes


def file_notes(saved: FileInfo | None, current: FileInfo) -> list[str]:
    """Say how the data differs from the data a configuration was saved for.

    Args:
        saved: What the data looked like when the configuration was saved,
            or `None` if that is not known.
        current: What the data looks like now.

    Returns:
        One message per difference, empty if the two are the same or if
        `saved` is `None`.

    Examples:
        >>> was = FileInfo("a.tseda", 10, 3, 1000.0)
        >>> now = FileInfo("b.tseda", 10, 4, 1000.0)
        >>> for note in file_notes(was, now):
        ...     print(note)
        Saved for the file 'a.tseda', this file is 'b.tseda'.
        Saved for 3 populations, this file has 4.
    """
    if saved is None:
        return []
    notes = []
    if saved.name != current.name:
        notes.append(
            f"Saved for the file {saved.name!r}, this file is "
            f"{current.name!r}."
        )
    for label, was, now in (
        ("individuals", saved.num_individuals, current.num_individuals),
        ("populations", saved.num_populations, current.num_populations),
    ):
        if was != now:
            notes.append(f"Saved for {was} {label}, this file has {now}.")
    if saved.sequence_length != current.sequence_length:
        notes.append(
            f"Saved for a sequence of length {saved.sequence_length:g}, "
            f"this file has {current.sequence_length:g}."
        )
    return notes


class ConfigStore:
    """The named configurations of one data file.

    The configurations are in the sidecar of the data file, `<file>` plus
    `.configs.json`, in the same folder. The sidecar is created by the first
    `save`; before that, the store is empty and nothing is written.

    Attributes:
        sidecar: Path of the file with the configurations.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     store = ConfigStore(pathlib.Path(folder) / "data.tseda")
        ...     store.names()
        ...     store.save("first", SelectionDescription(excluded_sets=[1]))
        ...     store.names(), store.load("first").description.excluded_sets
        []
        (['first'], frozenset({1}))
    """

    def __init__(self, path: str | os.PathLike) -> None:
        """Make the store of the data file `path`.

        Args:
            path: Path of the data file; it need not exist.
        """
        path = pathlib.Path(path)
        self.sidecar = path.with_name(path.name + SIDECAR_SUFFIX)

    def names(self) -> list[str]:
        """Return the names of the configurations, in order of saving."""
        return list(self._read()["configs"])

    def last_used(self) -> str | None:
        """Return the name of the configuration used last, if it exists."""
        data = self._read()
        last = data["last"]
        return last if last in data["configs"] else None

    def save(
        self,
        name: str,
        description: SelectionDescription,
        file: FileInfo | None = None,
    ) -> None:
        """Save a configuration, replacing one with the same name.

        The configuration becomes the one used last. A replaced
        configuration keeps its place in the order of `names`.

        Args:
            name: Name of the configuration; surrounding white space is
                removed.
            description: The choices to save.
            file: What identifies the data, for `file_notes`.

        Raises:
            ConfigStoreError: If the name is empty, the sidecar cannot be
                read, or it cannot be written.
        """
        name = _check_name(name)
        try:
            as_json = description_to_json(description)
        except ValueError as error:
            raise ConfigStoreError(
                f"The choices cannot be saved: {error}"
            ) from error
        data = self._read()
        data["configs"][name] = {
            "saved": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "file": dataclasses.asdict(file) if file else None,
            "description": as_json,
        }
        data["last"] = name
        self._write(data)

    def load(self, name: str) -> SavedConfig:
        """Return a saved configuration.

        Args:
            name: Name of the configuration.

        Returns:
            The configuration. Nothing is written: see `use` to make it
            the one used last.

        Raises:
            ConfigStoreError: If there is no such configuration, or the
                sidecar cannot be read or the configuration in it is
                invalid.
        """
        configs = self._read()["configs"]
        if name not in configs:
            raise ConfigStoreError(f"There is no configuration {name!r}.")
        entry = configs[name]
        try:
            if not isinstance(entry, dict):
                raise ConfigStoreError("It must be an object.")
            description = description_from_json(entry["description"])
            info = _file_info(entry.get("file"))
            saved = str(entry["saved"])
        except (KeyError, ConfigStoreError) as error:
            raise ConfigStoreError(
                f"The configuration {name!r} in {self.sidecar} is not "
                f"valid: {error}"
            ) from error
        return SavedConfig(name, description, info, saved)

    def use(self, name: str) -> None:
        """Make a configuration the one used last.

        Args:
            name: Name of the configuration.

        Raises:
            ConfigStoreError: If there is no such configuration or the
                sidecar cannot be read or written.
        """
        data = self._read()
        if name not in data["configs"]:
            raise ConfigStoreError(f"There is no configuration {name!r}.")
        data["last"] = name
        self._write(data)

    def delete(self, name: str) -> None:
        """Delete a configuration.

        Args:
            name: Name of the configuration.

        Raises:
            ConfigStoreError: If there is no such configuration or the
                sidecar cannot be read or written.
        """
        data = self._read()
        if name not in data["configs"]:
            raise ConfigStoreError(f"There is no configuration {name!r}.")
        del data["configs"][name]
        self._write(data)

    def _read(self) -> dict[str, Any]:
        """Return the contents of the sidecar, empty if it does not exist."""
        empty: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "last": None,
            "configs": {},
        }
        try:
            text = self.sidecar.read_text()
        except FileNotFoundError:
            return empty
        except OSError as error:
            raise ConfigStoreError(
                f"Cannot read {self.sidecar}: {error.strerror or error}"
            ) from error
        except UnicodeError as error:
            raise ConfigStoreError(
                f"{self.sidecar} is not text in the encoding it is read "
                f"with: {error}"
            ) from error
        try:
            data = json.loads(text)
        except (ValueError, RecursionError) as error:
            raise ConfigStoreError(
                f"{self.sidecar} is not valid JSON: {error}"
            ) from error
        if not isinstance(data, dict) or not isinstance(
            data.get("configs"), dict
        ):
            raise ConfigStoreError(
                f"{self.sidecar} does not hold configurations."
            )
        if data.get("schema") != SCHEMA_VERSION:
            raise ConfigStoreError(
                f"{self.sidecar} has the schema version "
                f"{data.get('schema')!r}; this version of tseda reads "
                f"{SCHEMA_VERSION}."
            )
        if not isinstance(data.setdefault("last", None), str | None):
            raise ConfigStoreError(
                f"{self.sidecar} has {data['last']!r} as the last used "
                "configuration, which is not a name."
            )
        return data

    def _write(self, data: dict[str, Any]) -> None:
        """Replace the sidecar with `data`, all at once."""
        folder = self.sidecar.parent
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                dir=folder,
                prefix=".tseda-configs-",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = handle.name
                json.dump(data, handle, indent=2)
                handle.write("\n")
            os.replace(temporary, self.sidecar)
        except (OSError, TypeError, ValueError) as error:
            if temporary is not None:
                pathlib.Path(temporary).unlink(missing_ok=True)
            reason = getattr(error, "strerror", None) or error
            raise ConfigStoreError(
                f"Cannot write {self.sidecar}: {reason}"
            ) from error


def _is_finite_number(value: Any) -> bool:
    """Tell whether `value` is a number that can be formatted as a float.

    A boolean, `NaN`, an infinity and an integer too large for a float are
    not.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _file_info(data: Any) -> FileInfo | None:
    """Return the `FileInfo` of saved data, or raise `ConfigStoreError`."""
    if data is None:
        return None
    fields = [field.name for field in dataclasses.fields(FileInfo)]
    if not isinstance(data, dict) or set(data) != set(fields):
        raise ConfigStoreError(f"'file' must have the parts {fields}.")
    is_number = _is_finite_number(data["sequence_length"])
    good = (
        isinstance(data["name"], str)
        and _is_int(data["num_individuals"])
        and _is_int(data["num_populations"])
        and is_number
    )
    if not good:
        raise ConfigStoreError(
            "'file' must have a name, two counts and a sequence length."
        )
    return FileInfo(**data)


def _check_name(name: str) -> str:
    """Return the name without surrounding white space, if it is not empty."""
    name = str(name).strip()
    if not name:
        raise ConfigStoreError("Give the configuration a name.")
    return name
