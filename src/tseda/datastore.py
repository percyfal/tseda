"""This module provides a collection of classes and functions for analyzing and
visualizing population genetic data. It uses the `tsbrowse` library for working
with TreeSequence data and the `panel` library for creating interactive
visualizations.

Key Classes:

- `SampleSetsTable`: Manages and displays information about sample sets,
including
    their names, colors, and predefined status.
- `IndividualsTable`: Handles individual data, including their population,
sample set
    assignments, and selection status. Enables filtering and modification of
    individual
    attributes.
- `DataStore`: Provides access to the underlying TreeSequence data, sample
sets,
    and individuals data. Also includes methods for calculating haplotype
    GNNs and
    retrieving sample and population information.

Methods:

- `make_individuals_table`: Creates an `IndividualsTable` object from a given
TreeSequence.
- `make_sample_sets_table`: Creates a `SampleSetsTable` object from a given
TreeSequence.
- `preprocess`: Calls `make_individuals_table`and `make_sample_sets_table`.
"""

import math
from collections.abc import Callable
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import panel as pn
import param
from panel.viewable import Viewer

from tseda import config, model, selection
from tseda.logging import app_logger as logger
from tseda.model import Individual, SampleSet
from tseda.selection_model import Selection


def apply_change(
    selection: Selection,
    change: Callable[[], object],
    *,
    refused: Callable[[str], None],
    accepted: Callable[[], None],
    sync: Callable[[], None],
) -> bool:
    """Run a change of a selection and report why it was refused.

    Args:
        selection: The model that is changed.
        change: Calls a method of `selection` that changes it.
        refused: Called with the message of a refused change.
        accepted: Called when the change was made, to clear a message.
        sync: Called to bring the view in step with the selection after a
            refusal or after an observer failed.

    Returns:
        True if the selection accepted the change.

    Raises:
        Exception: Whatever an observer of the selection raised after the
            change was made (the selection is then different, so it is not
            a refusal); `sync` has been called when it is raised. A
            `ValueError` that leaves the selection as it was is a refusal
            and is not raised.
    """
    version = selection.version
    try:
        change()
    except Exception as error:
        if selection.version != version:
            # Made, then an observer failed: show what was made.
            accepted()
            sync()
            raise
        if not isinstance(error, ValueError):
            raise
        refused(str(error))
        sync()
        return False
    accepted()
    return True


class SampleSetsTable(Viewer):
    """SampleSetsTable class represents a table for managing sample sets.

    Attributes:
        columns (list):
            The default columns displayed in the table (["name", "color",
            "predefined"]).
        editors (dict):
            Dictionary specifying editor types for each column in the table.
        formatters (dict):
            Dictionary defining formatters for each column.
        create_sample_set_textinput (String):
            Parameter for entering a new sample set name (default=None).
        create_sample_set_button (pn.widget.Button):
            Button to create sample set (one per table).
        remove_sample_set_select (pn.widgets.Select):
            The sample sets that were added and can be removed (one per
            table).
        remove_sample_set_button (pn.widgets.Button):
            Button to remove the chosen sample set (one per table).
        sample_set_warning (pn.pane.Alert):
            Warning alert for refused sample set edits (one per table).
        table (param.DataFrame):
            DataFrame holding the sample sets. Once the table is attached to
            a `Selection` it is a copy of `selection.sample_sets`, replaced
            after every change of the selection; never edit it in place.
        selection (Selection):
            The model that holds the edits (set by `attach`).

    Methods:
        tooltip() -> pn.widgets.TooltipIcon:
            Returns a tooltip for the table.
        def __panel__():
            Creates the main panel for the table with functionalities.
        get_ids() -> List:
            Returns a list of sample set IDs.
        sidebar_table() -> pn.Column:
            Generates a sidebar table with quick view functionalities.
        sidebar() - > pn.Column:
            Creates the sidebar with options for managing sample sets.
        color_by_name (dict):
            Returns a dictionary with sample set colors as key-value pairs
            (name-color).
        names (dict):
            Returns a dictionary with sample set names as key-value pairs
            (index-name).
        loc(self, i: int) -> pd.core.series.Series:
            Returns a pd.core.series.Series (row) of a dataframe for a
            specific id
    """

    columns = ["name", "color", "predefined"]
    editors = {
        "name": {"type": "input", "validator": "unique", "search": True},
        "color": {
            "type": "list",
            "values": [
                {
                    "value": color,
                    "label": (
                        f'<div style="background-color:{color}; '
                        f'width: 100%; height: 20px;"></div>'
                    ),
                }
                for color in config.COLORS
            ],
        },
        "predefined": None,
    }
    formatters = {
        "color": {"type": "color"},
        "predefined": {"type": "tickCross"},
    }
    create_sample_set_textinput = param.String(
        doc="Enter name of new sample set.",
        default=None,
        label="Create new sample set",
    )
    table = param.DataFrame()

    selection = param.ClassSelector(class_=Selection, allow_None=True)

    def __init__(self, **params):
        super().__init__(**params)
        self._attached: Selection | None = None
        self.table.set_index(["sample_set_id"], inplace=True)
        self.data = self.param.table.rx()
        self.create_sample_set_button = pn.widgets.Button(
            description="Create new sample set.",
            name="Create",
            button_type="success",
            align="end",
            disabled=True,
        )
        self.remove_sample_set_select = pn.widgets.Select(
            name="Remove sample set",
            description=(
                "Only sample sets that were added can be removed. Their "
                "individuals go back to the sample set of their population."
            ),
            options={},
            disabled=True,
        )
        self.remove_sample_set_button = pn.widgets.Button(
            description="Remove the chosen sample set.",
            name="Remove",
            button_type="danger",
            align="end",
            disabled=True,
        )
        self.remove_sample_set_select.param.watch(
            self._refresh_removal, "value"
        )
        self.sample_set_warning = pn.pane.Alert(
            "", alert_type="warning", visible=False
        )
        # The browser sends the text of a text input when the input is left
        # or Enter is pressed, and not always before a click on the button
        # is handled. `value_input` is sent at every key stroke, so the
        # name is up to date when the button is pressed.
        self.create_sample_set_input = pn.widgets.TextInput(
            name=self.param.create_sample_set_textinput.label,
            description=self.param.create_sample_set_textinput.doc,
            value=self.create_sample_set_textinput or "",
            value_input=self.create_sample_set_textinput or "",
            disabled=True,
        )
        self.create_sample_set_input.param.watch(
            self._typed, ["value", "value_input"]
        )
        self.param.watch(self._show_name, "create_sample_set_textinput")
        # Registered here, before anything that depends on the button, so
        # the set exists when the pages that list sample sets update.
        self.create_sample_set_button.param.watch(
            self._create_sample_set, "value"
        )
        self.remove_sample_set_button.param.watch(
            self._remove_sample_set, "value"
        )

    def _typed(self, *events) -> None:
        """Keep the parameter equal to the text in the input."""
        self.create_sample_set_textinput = events[-1].new or None

    def _show_name(self, event) -> None:
        """Show the name in the input when the parameter is set from code."""
        text = event.new or ""
        widget = self.create_sample_set_input
        if text != widget.value_input or text != widget.value:
            self.create_sample_set_input.value = text
            self.create_sample_set_input.value_input = text

    def attach(self, selection: Selection) -> None:
        """Show and edit the sample sets of a selection.

        Until this is called the table cannot be edited: the Create button,
        the name input and the cells are disabled.

        Args:
            selection: The model; its sample sets replace `table`, now and
                after every change.

        Raises:
            ValueError: If the table already shows another selection. A
                table belongs to one selection, so make one table for each
                `DataStore`.
        """
        if self._attached is selection:
            return
        if self.selection is not None and self.selection is not selection:
            raise ValueError(
                "This sample sets table already shows another selection."
            )
        self._attached = selection
        self.selection = selection
        selection.param.watch(self._sync, "version")
        self.create_sample_set_button.disabled = False
        self.create_sample_set_input.disabled = False
        self._sync()

    def _sync(self, *events) -> None:
        """Replace `table` by the current sample sets of the selection."""
        if self.selection is not None:
            sample_sets = self.selection.sample_sets
            self.table = sample_sets
            self._offer_removable_sets(sample_sets)

    def _offer_removable_sets(self, sample_sets: pd.DataFrame) -> None:
        """Offer the sample sets that were added, keeping the choice."""
        added = sample_sets[~sample_sets["predefined"].astype(bool)]
        options = {
            f"{name} ({int(set_id)})": int(set_id)
            for set_id, name in added["name"].items()
        }
        select = self.remove_sample_set_select
        chosen = select.value if select.value in options.values() else None
        if options:
            # Without a placeholder Panel selects the first set, so Remove
            # would remove a set that nobody chose.
            options = {"Choose a set": None, **options}
        select.options = options
        select.value = chosen
        self._refresh_removal()

    def _refresh_removal(self, *events) -> None:
        """Enable the removal controls when there is a set to remove."""
        select = self.remove_sample_set_select
        attached = self._attached is not None
        select.disabled = not attached or len(select.options) == 0
        self.remove_sample_set_button.disabled = (
            not attached or select.value is None
        )

    def _warn(self, message: str) -> None:
        """Show a message about a refused edit."""
        self.sample_set_warning.object = message
        self.sample_set_warning.visible = True

    @property
    def tooltip(self) -> pn.widgets.TooltipIcon:
        """Returns a TooltipIcon widget containing instructions for editing
        sample set names and colors, and assigning individuals to sample sets.

        Returns:
            pn.widgets.TooltipIcon: A TooltipIcon widget displaying the
            instructions.
        """
        return pn.widgets.TooltipIcon(
            value=(
                "The name and color of each sample set are editable. In the "
                "color column, select a color from the dropdown list. In the "
                "individuals table, you can assign individuals to sample "
                "sets. A sample set that was added can be removed; its "
                "individuals go back to the sample set of their population."
            ),
        )

    def _apply(self, change: Callable[[], object]) -> bool:
        """Run a change of the selection and show why it was refused.

        Returns:
            True if the selection accepted the change; see `apply_change`
            for what is raised.
        """
        assert self.selection is not None
        return apply_change(
            self.selection,
            change,
            refused=self._warn,
            accepted=lambda: setattr(
                self.sample_set_warning, "visible", False
            ),
            sync=self._sync,
        )

    def _create_sample_set(self, event) -> None:
        """Add the sample set named in the text input to the selection."""
        if self.selection is None:
            return
        version = self.selection.version
        name = self.create_sample_set_textinput or ""
        try:
            self._apply(lambda: self.selection.add_sample_set(name))
        finally:
            if self.selection.version != version:
                self.create_sample_set_textinput = None

    def _remove_sample_set(self, event) -> None:
        """Remove the sample set chosen in the select from the selection."""
        selection = self.selection
        sample_set_id = self.remove_sample_set_select.value
        if selection is None or sample_set_id is None:
            return
        self._apply(lambda: selection.remove_sample_set(sample_set_id))

    def _edit_sample_set(self, tabulator: pn.widgets.Tabulator, event) -> None:
        """Pass an edit of a cell of a table to the selection.

        The table is replaced afterwards when the edit is refused or changes
        nothing, so the cell shows what the selection holds.
        """
        if self.selection is None:
            return
        selection = self.selection
        sample_set_id = int(tabulator.value.index[event.row])
        version = selection.version
        if event.column == "name":
            change = lambda: selection.rename_sample_set(  # noqa: E731
                sample_set_id, event.value
            )
        elif event.column == "color":
            change = lambda: selection.recolor_sample_set(  # noqa: E731
                sample_set_id, event.value
            )
        else:

            def change():
                raise ValueError(f"The column {event.column} is read-only.")

        if self._apply(change) and selection.version == version:
            # Accepted, but nothing changed (for example a name with
            # spaces around it): show what the model holds.
            self._sync()

    def _tabulator(self, **kwargs) -> pn.widgets.Tabulator:
        """Return a table of the sample sets whose edits go to the model."""
        tabulator = pn.widgets.Tabulator(
            self.data,
            layout="fit_data_table",
            selectable=True,
            page_size=10,
            pagination="remote",
            margin=10,
            formatters=self.formatters,
            editors=self.editors,
            # Follows the attachment, also for tables made before `attach`.
            disabled=self.param.selection.rx.is_(None),
            **kwargs,
        )
        tabulator.on_edit(
            lambda event: self._edit_sample_set(tabulator, event)
        )
        return tabulator

    def get_ids(self) -> List:
        """Returns the sample set IDs.

        Returns:
            List: A list of the sample set IDs as integers

        Raises:
            TypeError: If the sample set table is not a valid
                Dataframe (not yet populated)
        """
        if isinstance(self.table, pd.DataFrame):
            return self.table.index.values.tolist()
        else:
            raise TypeError("self.table is not a valid pandas DataFrame.")

    @property
    def color_by_name(self) -> Dict[str, str]:
        """Return the color of all sample sets as a dictionary with sample set
        names as keys.

        Returns:
            Dict: dictionary of colors
        """
        return selection.colors_by_name(self.data.rx.value)

    @property
    def names(self) -> Dict[int, str]:
        # TODO: see why this is called 6 times in a row - unnecessary
        """Return the names of all sample sets as a dictionary.

        Returns:
            Dict: dictionary of indices (int) as keys and
            names (str) as values
        """
        return selection.sample_set_names(self.data.rx.value)

    def loc(self, i: int) -> pd.core.series.Series:
        """Returns sample set pd.core.series.Series object (dataframe row) by
        index.

        Arguments:
            i: Index for the sample set wanted

        Returns:
            pd.core.series.Series object:
                Containing name, color and predefined status.
        """
        return self.data.rx.value.loc[i]

    def __panel__(self) -> pn.Column:
        """Returns the main content of the page.

        Returns:
            pn.Column: The layout for the main content area.
        """
        table = self._tabulator(
            configuration={"rowHeight": 40},
            height=500,
        )
        return pn.Column(
            self.tooltip,
            table,
        )

    def sidebar_table(self) -> pn.Card:
        """Generates a sidebar table with quick view functionalities.

        Returns:
            pn.Card: The layout for the sidebar.
        """
        table = self._tabulator(hidden_columns=["id"])
        return pn.Card(
            pn.Column(self.tooltip, table, self.sample_set_warning),
            title="Sample sets table quick view",
            collapsed=True,
            header_background=config.SIDEBAR_BACKGROUND,
            active_header_background=config.SIDEBAR_BACKGROUND,
            styles=config.VCARD_STYLE,
        )

    def sidebar(self) -> pn.Column:
        """Returns the content of the sidebar.

        Returns:
            pn.Column: The layout for the sidebar.
        """
        return pn.Column(
            pn.Card(
                self.create_sample_set_input,
                self.create_sample_set_button,
                pn.Row(
                    self.remove_sample_set_select,
                    self.remove_sample_set_button,
                ),
                title="Sample sets table options",
                collapsed=False,
                header_background=config.SIDEBAR_BACKGROUND,
                active_header_background=config.SIDEBAR_BACKGROUND,
                styles=config.VCARD_STYLE,
            ),
            self.sample_set_warning,
        )


class IndividualsTable(Viewer):
    """Class represents a table for managing individuals and perform
    calculations to change filters.

    Attributes:
        sample_sets_table (param.ClassSelector):
            ClassSelector for the SampleSetsTable class.
        columns (list):
            The default columns displayed in the table (["name", "color",
            "predefined"]).
        editors (dict):
            Dictionary specifying editor types for each column in the table.
        formatters (dict):
            Dictionary defining formatters for each column.
        filters (dict):
            Filter configurations for the columns.
        table (param.DataFrame):
            Underlying data stored as a DataFrame.
        page_size (param.Selector):
            Number of rows per page to display.
        sample_select (pn.widgets.MultiChoice):
            Widget for selecting sample sets.
        population_from (pn.widgets.Select):
            Widget for selecting the original population ID.
        sample_set_to (pn.widgets.Select):
            Widget for selecting the new sample set ID.
        mod_update_button (pn.widgets.Button):
            Button to apply reassignment of population IDs.
        restore_button (pn.widgets.Button):
            Button to restore data to its original state.
        data_mod_warning (pn.pane.Alert):
            Warning alert for invalid modifications.


    Methods:

        tooltip()  -> pn.widgets.TooltipIcon :
            Returns a TooltipIcon widget containing information about the
            individuals
            table and how to edit it.

        sample_sets(only_selected: Optional[bool] = True):
            Returns a dictionary with a sample set id to samples list mapping.

        get_population_ids() -> List[int]:
            Returns a sorted list of unique population IDs present in the data.

        get_sample_set_ids() -> List[int]:
            Returns a sorted list of unique sample set IDs present in the data.
            This method combines IDs from two sources:
                1. Underlying data ("sample_set_id" column).
                2. Optional SampleSetsTable object (if defined).

        sample2ind -> Dict[int, int]:
            Creates a dictionary mapping sample (tskit node) IDs to
            individual IDs.

        samples():
            Yields all sample (tskit node) IDs present in the data.

        loc(i: int) -> pd.core.series.Series:
            Returns the individual data (pd.Series) for a specific index (ID).

        attach(selection):
            Show and change the individuals of a `Selection`.

        __panel__ -> pn.Column:
            The table; it follows the selection and is drawn again only
            when the page size changes.

        options_sidebar() -> pn.Card:
            Creates a Panel card containing options for the individuals table:
                - Page size selector.
                - Sample set selector.

        modification_sidebar() -> pn.Column:
            Creates a Panel column containing data modification options:
                - Card with population from and sample set to selectors.
                - Restore and update buttons.
                - Warning message for invalid data.
    """

    sample_sets_table = param.ClassSelector(class_=SampleSetsTable)
    columns = [
        "color",
        "population",
        "sample_set_id",
        "name_sample_set",
        "name_individual",
        "longitude",
        "latitude",
        "selected",
    ]
    editors = {k: None for k in columns}
    editors["sample_set_id"] = {
        "type": "number",
        "valueLookup": True,
    }
    editors["selected"] = {
        "type": "list",
        "values": [False, True],
        "valuesLookup": True,
    }
    formatters = {
        "selected": {"type": "tickCross"},
        "color": {"type": "color"},
    }
    filters = {
        "name_individual": {
            "type": "input",
            "func": "like",
            "placeholder": "Enter name",
        },
        "population": {
            "type": "input",
            "func": "like",
            "placeholder": "Enter ID",
        },
        "sample_set_id": {
            "type": "input",
            "func": "like",
            "placeholder": "Enter ID",
        },
        "selected": {
            "type": "tickCross",
            "tristate": True,
            "indeterminateValue": None,
        },
        "name_sample_set": {
            "type": "input",
            "func": "like",
            "placeholder": "Enter name",
        },
    }
    table = param.DataFrame()
    page_size = param.Selector(
        objects=[10, 20, 50, 100, 200, 500],
        default=20,
        doc="Number of rows per page to display",
    )
    selection = param.ClassSelector(class_=Selection, allow_None=True)
    version = param.Integer(
        default=0,
        constant=True,
        doc=(
            "The `version` of the selection this table last showed. It "
            "changes when the table is replaced, so what is on the same "
            "page as the table (the map) can follow it."
        ),
    )

    MISSING_REASSIGNMENT = (
        "Please enter a valid population ID and a non-negative new sample "
        "set ID"
    )

    def __init__(self, **params):
        super().__init__(**params)
        self._attached: Selection | None = None
        self._syncing = False
        self.table.set_index(["id"], inplace=True)
        self.data = self.param.table.rx()
        # The controls act on the selection, so they wait for `attach`.
        unattached = True
        all_sample_set_ids = self.get_sample_set_ids()
        self.sample_select = pn.widgets.MultiChoice(
            name="Select sample sets",
            description="Select samples based on the sample set ID.",
            options=all_sample_set_ids,
            value=all_sample_set_ids,
            disabled=unattached,
        )
        self.population_from = pn.widgets.Select(
            name="Original population ID",
            value=None,
            sizing_mode="stretch_width",
            description="Reassign individuals with this population ID.",
            disabled=unattached,
        )
        self.sample_set_to = pn.widgets.Select(
            name="New sample set ID",
            value=None,
            sizing_mode="stretch_width",
            description="Reassign individuals to this sample set ID.",
            disabled=unattached,
        )
        self.mod_update_button = pn.widgets.Button(
            name="Reassign",
            button_type="success",
            margin=(10, 10),
            description="Apply reassignment.",
            disabled=unattached,
        )
        self.restore_button = pn.widgets.Button(
            name="Restore",
            button_type="danger",
            margin=(10, 10),
            description="Restore sample sets to their original state.",
            disabled=unattached,
        )
        self.clear_overrides_button = pn.widgets.Button(
            name="Clear manual choices",
            button_type="warning",
            margin=(10, 10),
            description=(
                "Forget the individuals that were selected or deselected "
                "by hand, so that their sample sets decide again. Restore "
                "undoes moves between sample sets."
            ),
            disabled=unattached,
        )
        self.data_mod_warning = pn.pane.Alert(
            self.MISSING_REASSIGNMENT,
            alert_type="warning",
            visible=False,
        )
        self.sample_select.param.watch(self._choose_sets, "value")
        self.mod_update_button.param.watch(self._reassign, "value")
        self.restore_button.param.watch(self._restore, "value")
        self.clear_overrides_button.param.watch(self._clear_overrides, "value")

    def attach(self, selection: Selection) -> None:
        """Show and change the individuals of a selection.

        Until this is called the controls are disabled. The table is
        replaced by the individuals of the selection, now and after every
        change, so the pages that read `data` see the selection.

        Args:
            selection: The model. Attach the sample sets table first, as
                this table shows their names and colours.

        Raises:
            ValueError: If the table already shows another selection. A
                table belongs to one selection, so make one table for each
                `DataStore`.
        """
        if self._attached is selection:
            return
        if self.selection is not None and self.selection is not selection:
            raise ValueError(
                "This individuals table already shows another selection."
            )
        self._attached = selection
        self.selection = selection
        selection.param.watch(self._sync, "version")
        for control in self._controls():
            control.disabled = False
        self._sync()
        # Also tells what was drawn before, if the version did not change.
        self.param.trigger("version")

    def _controls(self) -> tuple[pn.widgets.Widget, ...]:
        """Return the widgets that change the selection."""
        return (
            self.sample_select,
            self.population_from,
            self.sample_set_to,
            self.mod_update_button,
            self.restore_button,
            self.clear_overrides_button,
        )

    def _sync(self, *events) -> None:
        """Show the individuals and the choices of the selection."""
        selection = self.selection
        if selection is None:
            return
        self.table = selection.individuals
        self._syncing = True
        try:
            offered = selection.populated_sample_sets()
            excluded = selection.description.excluded_sets
            self.sample_select.options = offered
            self.sample_select.value = [
                i for i in offered if i not in excluded
            ]
            self.population_from.options = self.get_population_ids()
            self.sample_set_to.options = sorted(
                {int(i) for i in self.table["sample_set_id"]}
                | {int(i) for i in selection.sample_sets.index}
            )
        finally:
            self._syncing = False
        with param.edit_constant(self):
            self.version = selection.version

    def _warn(self, message: str) -> None:
        """Show a message about a refused change."""
        self.data_mod_warning.object = message
        self.data_mod_warning.visible = True

    def _apply(self, change: Callable[[], object]) -> bool:
        """Run a change of the selection and show why it was refused.

        Returns:
            True if the selection accepted the change; see `apply_change`
            for what is raised.
        """
        assert self.selection is not None
        return apply_change(
            self.selection,
            change,
            refused=self._warn,
            accepted=lambda: setattr(self.data_mod_warning, "visible", False),
            sync=self._sync,
        )

    def _choose_sets(self, event) -> None:
        """Select the individuals of the sample sets chosen in the list."""
        selection = self.selection
        # `_sync` sets the list too, and its intermediate values (while the
        # options change) must not be taken for a choice of the user.
        if self._syncing or selection is None:
            return
        self._apply(lambda: selection.choose_sets(event.new))

    def _reassign(self, event) -> None:
        """Move the individuals of a population to another sample set."""
        selection = self.selection
        if selection is None:
            return
        population = self.population_from.value
        sample_set_id = self.sample_set_to.value
        if population is None or sample_set_id is None:
            self._warn(self.MISSING_REASSIGNMENT)
            return
        self._apply(
            lambda: selection.reassign(int(population), int(sample_set_id))
        )

    def _restore(self, event) -> None:
        """Put the individuals back in the sample sets of their population."""
        selection = self.selection
        if selection is None:
            return
        self._apply(selection.restore)

    def _clear_overrides(self, event) -> None:
        """Let the sample sets decide which individuals are selected."""
        selection = self.selection
        if selection is None:
            return
        self._apply(selection.clear_overrides)

    @property
    def tooltip(self) -> pn.widgets.TooltipIcon:
        """Returns a TooltipIcon widget containing information about the
        individuals table and how to edit it.

        Returns:
            pn.widgets.TooltipIcon: A TooltipIcon widget displaying
            information.
        """
        return pn.widgets.TooltipIcon(
            value=(
                "Individuals table with columns relevant for modifying plots. "
                "The `population` column is immutable and displays the "
                "population id of the individual, as assigned during "
                "inference. The `sample_set_id` column is editable: click a "
                "cell and enter the id of a sample set to move the "
                "individual. The `selected` column indicates whether an "
                "individual is included in the analyses, and can be "
                "toggled to include or exclude individuals of choice; such "
                "a choice stays when sample sets are selected, until "
                "`Clear manual choices`. Individuals lacking geolocation "
                "coordinates (`longitude`/`latitude`) are not displayed in "
                "the GeoMap plots."
            ),
        )

    def sample_sets(self, only_selected: Optional[bool] = True):
        """Returns a dictionary with a sample set id to samples list mapping.

        Arguments:
            only_selected (bool, optional): If True, only considers
            individuals marked as selected in the table. Defaults to True.

        Returns:
            dict: A dictionary where keys are sample set IDs and values are
            lists of samples (tskit node IDs) belonging to that set. If
            `only_selected` is True, only samples marked as selected are
            included in the lists.
        """
        return selection.sample_sets_of(
            self.data.rx.value, bool(only_selected)
        )

    def get_population_ids(self) -> List[int]:
        """Returns a sorted list of unique population IDs present in the data.

        Returns:
            list: A list containing all unique population IDs in the table.
        """
        return sorted(self.data.rx.value["population"].unique().tolist())

    def get_sample_set_ids(self) -> List[int]:
        """Returns a sorted list of unique sample set IDs present in the data.

        This method combines sample set IDs from two sources:

        1. Unique IDs from the "sample_set_id" column of the underlying data
           (self.data.rx.value).
        2. (Optional) IDs retrieved from the SampleSetsTable object
           (accessed through self.sample_sets_table) iff it is defined.

        Returns:
            list: A sorted list containing all unique sample set IDs found in
            the data and potentially from the `SampleSetsTable`.
        """
        individuals_sets = sorted(self.data.rx.value["sample_set_id"].tolist())
        if self.sample_sets_table is not None:  # Nonetype when not yet defined
            individuals_sets = (
                individuals_sets + self.sample_sets_table.get_ids()
            )
        return sorted(list(set(individuals_sets)))

    @property
    def sample2ind(self) -> Dict[int, int]:
        """Creates a dictionary that maps sample (tskit node) IDs to individual
        IDs.

        This method iterates through the underlying data and builds a
        dictionary where:
        Keys are sample (tskit node) IDs. Values are the corresponding
        individual IDs
        (indices) in the data.

        Returns:
            dict: A dictionary mapping sample (tskit node) IDs to their
            corresponding
            individual IDs.
        """
        return selection.sample_to_individual(self.data.rx.value)

    def samples(self):
        """Yields all sample (tskit node) IDs present in the data.

        This method iterates through the underlying data and yields each sample
        (tskit node) ID.

        Yields:
            int: Sample (tskit node) ID from the data.
        """

        yield from selection.all_nodes(self.data.rx.value)

    def loc(self, i: int) -> pd.core.series.Series:
        """Returns the individual data, pd.core.series.Series object, for a
        specific index (ID) i.

        Arguments:
            i (int): The index (ID) of the individual to retrieve.

        Returns:
            pd.core.series.Series: A pandas Series representing the individual
            data corresponding to the provided index.
        """
        return self.data.rx.value.loc[i]

    def _combined(
        self, individuals: pd.DataFrame, sample_sets: pd.DataFrame
    ) -> pd.DataFrame:
        """Join the individuals with the sample sets they are in.

        Args:
            individuals: The individuals, indexed by individual id.
            sample_sets: The sample sets, indexed by sample set id.

        Returns:
            One row for each individual in a sample set of `sample_sets`
            (the others are left out), indexed by individual id, with the
            columns of `columns`. Columns that both tables have get the
            suffix `_individual` or `_sample_set`.
        """
        combined = pd.merge(
            individuals,
            sample_sets,
            left_on="sample_set_id",
            right_index=True,
            suffixes=("_individual", "_sample_set"),
        )
        combined["id"] = combined.index
        return pd.DataFrame(combined[self.columns])

    def _tabulator(self) -> pn.widgets.Tabulator:
        """Return the table of the individuals and their sample sets.

        Its value follows the two tables, so it is not made again when the
        selection changes and keeps its page and sorting. Edits of cells go
        to the selection.
        """
        assert self.sample_sets_table is not None
        value = pn.bind(
            self._combined,
            self.param.table,
            self.sample_sets_table.param.table,
        )
        tabulator = pn.widgets.Tabulator(
            value,
            pagination="remote",
            layout="fit_columns",
            selectable=True,
            page_size=self.page_size,
            formatters=self.formatters,
            editors=self.editors,
            sorters=[
                {"field": "id", "dir": "asc"},
                {"field": "selected", "dir": "des"},
            ],
            margin=10,
            sizing_mode="stretch_both",
            text_align={col: "right" for col in self.columns},
            header_filters=self.filters,
            # Follows the attachment, also for tables made before `attach`.
            disabled=self.param.selection.rx.is_(None),
        )
        tabulator.on_edit(
            lambda event: self._edit_individual(tabulator, event)
        )
        return tabulator

    @staticmethod
    def _whole_number(value: object) -> int:
        """Return a cell value as a sample set id.

        Raises:
            ValueError: If it is empty or not a whole number.
        """
        try:
            number = float(value)  # pyright: ignore[reportArgumentType]
        except (TypeError, ValueError):
            number = float("nan")
        if not math.isfinite(number) or number != int(number):
            raise ValueError(
                f"Enter the id of a sample set, a whole number, not {value!r}."
            )
        return int(number)

    @staticmethod
    def _tick(value: object) -> bool:
        """Return the value of a `selected` cell.

        Raises:
            ValueError: If it is neither a boolean nor "true" or "false".
        """
        if isinstance(value, str) and value.lower() in {"true", "false"}:
            return value.lower() == "true"
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        raise ValueError(f"Select or deselect with a tick (not {value!r}).")

    def _edit_individual(self, tabulator: pn.widgets.Tabulator, event) -> None:
        """Pass an edit of a cell of the table to the selection.

        The table is made to show the selection again when the edit is
        refused or changes nothing, so the cell shows what the selection
        holds.
        """
        selection = self.selection
        if selection is None:
            return
        individual = int(tabulator.value.index[event.row])
        version = selection.version

        def change():
            if event.column == "sample_set_id":
                target = self._whole_number(event.value)
                if target not in self.sample_sets_table.table.index:
                    # The table joins the sample sets, so it would lose the
                    # individual, and the map has no colour for it.
                    raise ValueError(
                        f"Sample set {target} has no row in the sample "
                        "sets table; add it there first."
                    )
                selection.assign(individual, target)
            elif event.column == "selected":
                selection.override(individual, self._tick(event.value))
            else:
                raise ValueError(f"The column {event.column} is read-only.")

        if self._apply(change) and selection.version == version:
            self._sync()

    @pn.depends("page_size")
    def __panel__(self) -> pn.Column:
        """Returns the table of the individuals.

        The table follows the selection by itself; this is drawn again only
        when the page size changes.

        Returns:
            pn.Column: The layout for the main content area.
        """
        return pn.Column(
            pn.Row(self.tooltip, align=("start", "end")),
            self.data_mod_warning,
            self._tabulator(),
        )

    def options_sidebar(self) -> pn.Card:
        """Creates a Panel card containing options for the individuals table.

        Returns:
            pn.Card: A Panel card containing the following options:
                - Page size selector: Allows the user to adjust the number of
                rows per page.
                - Sample set selector: Allows the user to select specific
                sample sets to filter the data.
        """
        return pn.Card(
            self.param.page_size,
            self.sample_select,
            collapsed=False,
            title="Individuals table options",
            header_background=config.SIDEBAR_BACKGROUND,
            active_header_background=config.SIDEBAR_BACKGROUND,
            styles=config.VCARD_STYLE,
        )

    def modification_sidebar(self) -> pn.Column:
        """Creates a Panel column containing the data modification options.

        Returns:
            pn.Column: A Panel column containing the following elements:
                - A card with the following options:
                    - Population from selector: Allows the user to select the
                      original population ID.
                    - Sample set to selector: Allows the user to select the
                      new sample set ID.
                    - Restore button: Resets modifications.
                    - Clear manual choices button: Forgets the individuals
                      selected or deselected by hand.
                    - Update button: Applies the modifications.
                - A warning message (`self.data_mod_warning`) that is displayed
                  when invalid data is entered.
        """
        modification_header = pn.pane.HTML(
            "<h4 style='margin: 0;'>Batch reassign individuals</h4>"
        )
        return pn.Column(
            pn.Card(
                modification_header,
                pn.Column(self.population_from, self.sample_set_to),
                pn.Row(
                    pn.Spacer(width=80),
                    self.restore_button,
                    self.mod_update_button,
                    align="end",
                ),
                pn.Row(self.clear_overrides_button, align="end"),
                collapsed=False,
                title="Data modification",
                header_background=config.SIDEBAR_BACKGROUND,
                active_header_background=config.SIDEBAR_BACKGROUND,
                styles=config.VCARD_STYLE,
            ),
            self.data_mod_warning,
        )


class DataStore(param.Parameterized):
    """Class representing a data store for managing and accessing data used for
    analysis. This class provides access to various data sources and
    functionalities related to individuals, sample sets, and the underlying
    TreeSequenceModel.

    Attributes:
        tsm (param.ClassSelector):
            ClassSelector for the model.TSModel object holding the TreeSequence
              data.
        sample_sets_table (param.ClassSelector):
            ClassSelector for the SampleSetsTable object managing sample set
            information.
        individuals_table (param.ClassSelector):
            ClassSelector for the IndividualsTable object handling individual
            data and filtering.
        selection (Selection):
            The model of the user's choices. Built from the two tables as
            they are when the store is made; the two tables show it and the
            sidebar controls change it. Tables that have choices of their
            own (another sample set than the population, a deselected
            individual) are refused.
        views (param.List, constant=True):
            A list of views to be displayed.

    Methods:
        color(self) -> pd.core.series.Series:
            Returns a pandas DataFrame containing the colors of selected
            individuals
            merged with their corresponding sample set names.
    """

    views = param.List(constant=True)

    def __init__(
        self,
        *,
        tsm: model.TSModel,
        sample_sets_table: SampleSetsTable,
        individuals_table: IndividualsTable,
        **params,
    ):
        super().__init__(**params)
        self.tsm = tsm
        self.sample_sets_table = sample_sets_table
        self.individuals_table = individuals_table
        added = ~sample_sets_table.data.rx.value["predefined"].astype(bool)
        if added.any():
            raise ValueError(
                "The sample sets table has sets that are not predefined "
                f"(ids {added[added].index.tolist()}). Sets are added with "
                "`DataStore.selection.add_sample_set`."
            )
        frame = individuals_table.data.rx.value
        if not (
            np.array_equal(
                frame["sample_set_id"].to_numpy(),
                frame["population"].to_numpy(),
            )
            and frame["selected"].astype(bool).all()
        ):
            raise ValueError(
                "The individuals table has choices of its own (a sample set "
                "other than the population, or a deselected individual). "
                "Make them with `DataStore.selection` instead."
            )
        self.selection = Selection(
            individuals_table.data.rx.value,
            sample_sets_table.data.rx.value,
            palette=config.COLORS,
        )
        # The sample sets first: the individuals table shows their names.
        sample_sets_table.attach(self.selection)
        individuals_table.attach(self.selection)

    @property
    def color(self) -> pd.core.series.Series:
        """Return colors of selected individuals."""
        return selection.individual_colors(
            self.individuals_table.data.rx.value,
            self.sample_sets_table.data.rx.value,
        )


def make_individuals_table(tsm: model.TSModel) -> IndividualsTable:
    """Creates an IndividualsTable object from the data in the provided TSModel
    object, by iterating through the individuals in the tree sequence and
    creates an Individual object for each one, creating a Pandas DataFrame
    populated with the individual level information.

    Arguments:
        tsm (model.TSModel): The TSModel object containing the tree
        sequence data.

    Returns:
        IndividualsTable: An IndividualsTable object populated with
        individual level information from the tree sequence.
    """
    result = []
    for ts_ind in tsm.ts.individuals():
        ind = Individual(individual=ts_ind)
        result.append(ind)
    return IndividualsTable(table=pd.DataFrame(result))


def make_sample_sets_table(tsm: model.TSModel) -> SampleSetsTable:
    """Creates a SampleSetsTable object from the data in the provided TSModel
    object, by iterating through the populations in the tree sequence and
    creates a SampleSet object for each one, creating a Pandas DataFrame
    populated with the population level information.

    Arguments:
        tsm (model.TSModel): The TSModel object containing the tree
        sequence data.

    Returns:
        SampleSet: A SampleSet object populated with
        population level information from the tree sequence.
    """
    result = []
    for ts_pop in tsm.ts.populations():
        ss = SampleSet(
            sample_set_id=ts_pop.id, population=ts_pop, predefined=True
        )
        result.append(ss)
    return SampleSetsTable(table=pd.DataFrame(result))


def make_tables(
    tsm: model.TSModel,
) -> Tuple[IndividualsTable, SampleSetsTable]:
    """Take a TSModel and creates IndividualsTable and SampleSetsTable objects
    from the data in the provided TSModel object.

    Arguments:
        tsm (model.TSModel): The TSModel object containing the tree sequence
        data.

    Returns:
        Tuple[IndividualsTable, SampleSetsTable]: A tuple containing two
        elements:
            IndividualsTable: An IndividualsTable object populated with
            individual
            information from the tree sequence.
            SampleSetsTable: A SampleSetsTable object populated with population
            information from the tree sequence.
    """
    logger.info(
        "Preprocessing data: making individuals and sample sets tables"
    )
    sample_sets_table = make_sample_sets_table(tsm)
    individuals_table = make_individuals_table(tsm)
    return individuals_table, sample_sets_table
