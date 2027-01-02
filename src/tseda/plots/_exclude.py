"""Leave sample sets out of a plot, with a choice in the controls."""

import panel as pn
import param


class ExcludesSampleSets(param.Parameterized):
    """Let the user leave some of the sample sets out of a plot.

    The plot keeps `excluded`, the keys of the sample sets that are left
    out, and offers them in `exclude`, a multi-choice widget that shows the
    names of the sample sets. By default nothing is excluded. The keys are
    remembered: a set that goes away and comes back is still excluded, a new
    set is shown, and renaming a set does not matter.

    Only the sample sets that have nodes are offered: a set without nodes
    is not drawn, so there is nothing to leave out (and its name could
    hide that of a set that is drawn). Its key stays excluded if it was.

    A plot that uses this class must have the parameters `sample_sets` and
    `names` and the methods `_name_of` and `_populated`, call
    `_setup_exclusion` in `_setup` and `_refresh_exclusion` in
    `_before_build`, and draw `shown_sample_sets()`. `excluded` is added to
    the parameters that the plot watches.
    """

    _watched = ("excluded",)

    excluded = param.List(
        default=[],
        doc=(
            "Keys of the sample sets that are left out of the plot. Keys "
            "that are not in `sample_sets` are remembered and take effect "
            "if the set comes back. By default no set is left out."
        ),
    )

    def _setup_exclusion(self) -> None:
        """Make the widget; call before the first drawing."""
        self._refreshing_exclusion = False
        self.exclude = pn.widgets.MultiChoice(
            name="Exclude sample sets",
            description="Sample sets to leave out of the plot.",
            value=[],
        )
        self.exclude.param.watch(self._exclusion_edited, "value")

    def _exclusion_edited(self, event) -> None:
        """Take a choice made in the widget, in code or in the browser.

        The widget only holds the excluded sets that are present, so the
        excluded keys that are away stay excluded.
        """
        if self._refreshing_exclusion:
            return
        offered = self._populated()
        away = [key for key in self.excluded if key not in offered]
        self.excluded = [*event.new, *away]

    def _refresh_exclusion(self) -> None:
        """Offer the current sample sets, by name, in the widget."""
        populated = self._populated()
        options = {self._name_of(key): key for key in populated}
        shown = [key for key in self.excluded if key in populated]
        relabelled = bool(shown) and options != dict(self.exclude.options)
        self._refreshing_exclusion = True
        try:
            self.exclude.options = options
            self.exclude.value = shown
            if relabelled:
                # Setting the options does not update the labels the browser
                # holds for the chosen sets; sending the value does.
                self.exclude.param.trigger("value")
        finally:
            self._refreshing_exclusion = False

    def shown_sample_sets(self) -> dict:
        """Return the sample sets that are not excluded, in order."""
        return {
            key: nodes
            for key, nodes in self.sample_sets.items()
            if key not in self.excluded
        }
