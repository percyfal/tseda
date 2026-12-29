"""A card to save and load named configurations of the selection.

The card is the user-facing part of `tseda.selection_store`: a name box with
a Save button, a list of the saved configurations with Load and Delete
buttons, and a message area. A configuration is what the user has chosen
(the sample sets made, their names and colours, and the individuals assigned
to them); it is saved next to the data file and can be loaded again, also in
a later session.

A configuration that does not fit the data is loaded as far as it fits, and
the card says what was left out. A configuration that would leave two sample
sets with the same name is not loaded. Nothing that goes wrong with the file
(unreadable, damaged, a folder that cannot be written) stops the app: the
card shows a message and the selection stays as it was.
"""

import panel as pn
from panel.viewable import Viewer

from tseda import config
from tseda.model import TSModel
from tseda.selection import (
    SelectionDescription,
    edit_problems,
    resolve,
    resolve_sample_sets,
    sample_set_problems,
)
from tseda.selection_model import Selection
from tseda.selection_store import (
    ConfigStore,
    ConfigStoreError,
    FileInfo,
    file_notes,
    fit,
)

HELP = (
    "Save the sample sets you made, with their names, colours and "
    "individuals, under a name, and load them again later. They are "
    "saved next to the data file."
)


def file_info(tsm: TSModel) -> FileInfo:
    """Describe the data file of a model for a saved configuration.

    Args:
        tsm: The model of the preprocessed tree sequence file.

    Returns:
        The name of the file and the size of its data.
    """
    ts = tsm.ts
    return FileInfo(
        name=tsm.full_path.name,
        num_individuals=ts.num_individuals,
        num_populations=ts.num_populations,
        sequence_length=ts.sequence_length,
    )


def new_problems(
    description: SelectionDescription, selection: Selection
) -> list[str]:
    """List what `description` would break that the data does not.

    The problems of the sample sets that the data has without any choices
    (for example individuals without a population) are not counted, as
    the user cannot cause them.

    Args:
        description: The choices to check, already fitted to the data.
        selection: The selection; only its tables of the data are used.

    Returns:
        One message per problem, empty if there is none.
    """
    individuals = selection.base_individuals
    base = selection.base_sample_sets

    def problems(choices: SelectionDescription) -> list[str]:
        sets = resolve_sample_sets(choices, base)
        return edit_problems(choices, base) + sample_set_problems(
            resolve(choices, individuals), sets
        )

    known = problems(SelectionDescription())
    return [text for text in problems(description) if text not in known]


class ConfigCard(Viewer):
    """The card with the controls for the saved configurations.

    Attributes:
        selection (Selection): The model that is saved and loaded.
        store (ConfigStore): The file with the saved configurations.
        file (FileInfo): What the data looks like, saved with each
            configuration to tell when it is loaded for other data.
        name_input (pn.widgets.TextInput): The name to save under.
        save_button (pn.widgets.Button): Saves the current choices.
        select (pn.widgets.Select): The saved configurations.
        load_button (pn.widgets.Button): Loads the chosen configuration.
        delete_button (pn.widgets.Button): Deletes it.
        message (pn.pane.Alert): The outcome of the last action; hidden
            at first.
    """

    def __init__(
        self,
        *,
        selection: Selection,
        store: ConfigStore,
        file: FileInfo,
        **params,
    ) -> None:
        """Make the card and fill the list with the saved names.

        Args:
            selection: The model to save and load.
            store: The file with the saved configurations.
            file: What the data looks like, saved with a configuration.
            **params: Parameters of `Viewer`.
        """
        super().__init__(**params)
        self.selection = selection
        self.store = store
        self.file = file
        self.name_input = pn.widgets.TextInput(
            name="Name", placeholder="Name of the configuration"
        )
        self.save_button = pn.widgets.Button(
            name="Save", button_type="primary"
        )
        self.select = pn.widgets.Select(name="Saved", options=[])
        self.load_button = pn.widgets.Button(name="Load")
        self.delete_button = pn.widgets.Button(name="Delete")
        self.message = pn.pane.Alert("", visible=False)
        self.save_button.param.watch(self._save, "clicks")
        self.load_button.param.watch(self._load_chosen, "clicks")
        self.delete_button.param.watch(self._delete, "clicks")
        self._card = pn.Card(
            pn.pane.Markdown(HELP),
            self.name_input,
            self.save_button,
            self.select,
            pn.Row(self.load_button, self.delete_button),
            self.message,
            title="Saved configurations",
            collapsed=False,
            header_background=config.SIDEBAR_BACKGROUND,
            active_header_background=config.SIDEBAR_BACKGROUND,
            styles=config.VCARD_STYLE,
        )
        self._refresh()

    def __panel__(self) -> pn.Card:
        """Return the card; it is the same object every time."""
        return self._card

    # ------------------------------------------------------------------
    # What the buttons do
    # ------------------------------------------------------------------

    def load_last(self) -> bool:
        """Load the configuration that was used last, if there is one.

        Meant for the start of a session. A file that cannot be read or a
        configuration that cannot be loaded is a message in the card.

        Returns:
            True if a configuration was loaded.
        """
        try:
            name = self.store.last_used()
        except ConfigStoreError as error:
            self._show("danger", [str(error)])
            return False
        if name is None:
            return False
        return self._load(name, opening=True)

    def _save(self, *events) -> None:
        """Save the current choices under the name in the box."""
        # `value_input` is what is in the box now. `value` waits for Enter,
        # so after a name was committed and the box cleared it is the old name.
        name = (self.name_input.value_input or "").strip()
        try:
            replaced = name in self.store.names()
            self.store.save(name, self.selection.description, self.file)
        except ConfigStoreError as error:
            self._fail("warning", [str(error)])
            return
        self._refresh(choose=name)
        verb = "Replaced" if replaced else "Saved"
        self._show("success", [f"{verb} the configuration {name!r}."])

    def _load_chosen(self, *events) -> None:
        """Load the configuration that is chosen in the list."""
        if self.select.value is None:
            self._show("warning", ["There is no configuration to load."])
            return
        self._load(self.select.value)

    def _delete(self, *events) -> None:
        """Delete the configuration that is chosen in the list."""
        name = self.select.value
        if name is None:
            self._show("warning", ["There is no configuration to delete."])
            return
        try:
            self.store.delete(name)
        except ConfigStoreError as error:
            self._fail("danger", [str(error)])
            return
        self._refresh()
        self._show("success", [f"Deleted the configuration {name!r}."])

    def _load(self, name: str, *, opening: bool = False) -> bool:
        """Apply a saved configuration to the selection.

        Args:
            name: Name of the configuration.
            opening: Whether this is the load at the start of a session,
                which says so in the message.

        Returns:
            True if the choices were applied (also with parts left out).
        """
        try:
            saved = self.store.load(name)
        except ConfigStoreError as error:
            self._fail("danger", [str(error)])
            return False
        not_loaded = f"The configuration {name!r} was not loaded."
        try:
            fitted, notes = fit(
                saved.description,
                self.selection.base_individuals.index,
                self.selection.base_sample_sets.index,
            )
            notes += file_notes(saved.file, self.file)
            problems = new_problems(fitted, self.selection)
        except (OverflowError, ValueError, TypeError) as error:
            # For example an id that does not fit the table of the data.
            self._fail("danger", [not_loaded, f"It cannot be used: {error}"])
            return False
        if problems:
            self._fail("danger", [not_loaded, *problems])
            return False
        failure = self._apply(fitted)
        if failure is not None:
            self._fail("danger", [failure])
            return False
        self._remember(name, notes)
        start = " (used last)" if opening else ""
        self._show(
            "warning" if notes else "success",
            [f"Loaded the configuration {name!r}{start}.", *notes],
        )
        self._refresh(choose=name)
        return True

    def _apply(self, description: SelectionDescription) -> str | None:
        """Give the selection its new choices.

        Returns:
            A message if the choices were not applied or a part of the app
            failed to follow the change, else `None`.
        """
        try:
            self.selection.set_description(description)
        except Exception as error:
            if self.selection.description == description:
                return (
                    "The choices were loaded, but a part of the app failed "
                    f"to follow: {error}"
                )
            return f"The choices could not be applied: {error}"
        return None

    def _remember(self, name: str, notes: list[str]) -> None:
        """Make `name` the one used last; a failure is only a note."""
        try:
            self.store.use(name)
        except ConfigStoreError as error:
            notes.append(f"It is not remembered as the last used: {error}")

    # ------------------------------------------------------------------
    # What the card shows
    # ------------------------------------------------------------------

    def _fail(self, kind: str, lines: list[str]) -> None:
        """Show a message about a failed action, after reading the names.

        The list is read again first, so that it is not stale after a
        failure, and its own message does not replace the one of the action.
        """
        self._refresh()
        self._show(kind, lines)

    def _refresh(self, choose: str | None = None) -> None:
        """Show the saved names in the list.

        Args:
            choose: The name to choose. Without it the name that is chosen
                stays if it still exists, else the one used last is chosen.
        """
        current = self.select.value
        try:
            names = self.store.names()
            last = self.store.last_used()
        except ConfigStoreError as error:
            self._show("danger", [str(error)])
            names, last = [], None
        self.select.options = names
        wanted = choose if choose in names else current
        if wanted not in names:
            wanted = last
        self.select.value = wanted if wanted in names else None
        for button in (self.load_button, self.delete_button):
            button.disabled = not names

    def _show(self, kind: str, lines: list[str]) -> None:
        """Show a message: the first line, then the others as a list."""
        text = lines[0]
        if len(lines) > 1:
            text += "\n\n" + "\n".join(f"- {line}" for line in lines[1:])
        self.message.alert_type = kind
        self.message.object = text
        self.message.visible = True
