"""Densities of a statistic's window values, by mode and window size."""

import pandas as pd
import panel as pn
import param

from tseda.compute import ONEWAY_STATS, window_densities
from tseda.widgets import DensityGrid
from tseda.widgets.boxplot import DEFAULT_COLORS

from ._accessible import HasAccessible
from ._base import RecolorsInPlace, SampleSetsPlot
from ._exclude import ExcludesSampleSets

NO_PLOT_TEXT = "**Give a sample set to see this plot.**"
NO_MODE_TEXT = (
    "**Choose a mode.** Branch mode is only available for calibrated trees."
)
NO_SIZE_TEXT = "**Choose at least one window size.**"
NO_DENSITY_TEXT = (
    "**No density to show.** A density needs window values that differ; "
    "try a smaller window size, or another statistic or mode."
)
DENSITY_TEXT = (
    "**Density plot** - How the window values of the statistic are "
    "distributed, for each sample set (colour). There is a panel for each "
    "combination of mode and window size, titled with both. Larger windows "
    "average over more of the genome, so their values are less spread "
    "out. Each panel has its own axes."
)
Z_TEXT = (
    " The values are Z scores: each sample set has its own mean subtracted "
    "and is divided by its own standard deviation, so the sets are "
    "compared by the shape of their distributions."
)


def window_size_label(size: float) -> str:
    """Return a window size as text, in kb or Mb when it is a round number.

    Examples:
        >>> window_size_label(10_000)
        '10 kb'
        >>> window_size_label(2_000_000)
        '2 Mb'
        >>> window_size_label(1_500)
        '1,500 bp'
    """
    if size >= 1_000_000 and size % 1_000_000 == 0:
        return f"{size // 1_000_000:,} Mb"
    if size >= 1_000 and size % 1_000 == 0:
        return f"{size // 1_000:,} kb"
    return f"{size:,} bp"


class DensityPlot(
    RecolorsInPlace, ExcludesSampleSets, HasAccessible, SampleSetsPlot
):
    """Plot the density of a statistic's window values in a grid.

    One panel for each combination of mode (rows) and window size
    (columns), with one density curve per sample set. The plot is made
    once and updated: assign to a parameter (or use `param.update` for
    several at once) and it redraws, whether the parameter is changed in
    code or with the widgets of `controls`. Assign a new dict to
    `sample_sets`, `names` or `colors`; changing one in place does not
    redraw. New colours alone are given to the existing grid and the
    densities are not computed again.

    With `accessible`, the window values are those of the accessible part of
    the genome, as for the statistics plots (see `OnewayStatsPlot`); a
    window without accessible sequence is left out of the density. The
    tree sequence is masked once for the same mask.

    Attributes:
        grid: The `DensityGrid` widget of the drawing, or None if nothing
            is drawn.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> plot = DensityPlot(ts=ts, sample_sets={"a": [0, 1], "b": [2, 3]})
        >>> plot.data().columns.tolist()
        ['mode', 'window_size', 'set', 'x', 'y']
    """

    _watched = (
        "colors",
        "statistic",
        "modes",
        "window_sizes",
        "z_transform",
        "panel_width",
        "panel_height",
    )

    panel_width = param.Integer(
        default=300,
        bounds=(50, None),
        doc="Width in pixels of the plot area of each panel of the grid.",
    )
    panel_height = param.Integer(
        default=200,
        bounds=(50, None),
        doc="Height in pixels of the plot area of each panel of the grid.",
    )
    colors = param.Dict(
        default={},
        doc=(
            "Mapping from sample set name to colour. Names without an "
            "entry get a colour from a default palette."
        ),
    )
    statistic = param.Selector(
        objects=list(ONEWAY_STATS),
        default="diversity",
        doc="Statistic. Names correspond to tskit method names.",
    )
    modes = param.ListSelector(
        default=["site"],
        objects=["site", "branch"],
        check_on_set=False,
        doc=(
            "Calculate the statistic on sites and/or on branches. Branch "
            "mode is only available for calibrated trees; it is left out "
            "for other trees."
        ),
    )
    window_sizes = param.ListSelector(
        default=[10_000, 100_000],
        objects=[1_000, 10_000, 100_000, 1_000_000],
        check_on_set=False,
        doc=(
            "Window sizes, in base pairs, one column of panels each. Any "
            "positive size can be given in code; the widget offers some."
        ),
    )
    _NO_VALUE_TEXT = (
        "A window without accessible sequence has no value and is left out "
        "of the density."
    )

    z_transform = param.Boolean(
        label="Z-transform",
        default=False,
        doc=(
            "Express the window values of each sample set as Z scores "
            "before the density is estimated."
        ),
    )

    def _setup(self) -> None:
        self.grid: DensityGrid | None = None
        self._offer_modes()
        self._setup_exclusion()

    def _update(self, *events) -> None:
        self._offer_modes()
        super()._update(*events)

    def _offer_modes(self) -> None:
        """Offer branch mode only if the trees are calibrated."""
        calibrated = (
            self.ts is not None and self.ts.time_units != "uncalibrated"
        )
        self.param.modes.objects = (
            ["site", "branch"] if calibrated else ["site"]
        )

    @property
    def controls(self) -> pn.Column:
        """The widgets of the options, with the choice of sets to exclude."""
        options = pn.Param(
            self,
            parameters=["statistic", "modes", "window_sizes", "z_transform"],
            show_name=False,
            margin=0,
            sizing_mode="stretch_width",
        )
        return self._assemble(options, self.exclude, choosers=[self.exclude])

    def _shown_labelled(self) -> dict:
        """Return the sample sets that are drawn, keyed by their names.

        Raises:
            ValueError: If two sample sets have the same name.
        """
        shown = {
            key: nodes
            for key, nodes in self.shown_sample_sets().items()
            if nodes
        }
        labels = self._labels(shown)
        return dict(zip(labels, shown.values(), strict=True))

    def _available_modes(self) -> list[str]:
        """Return the chosen modes that the trees allow."""
        calibrated = self.ts.time_units != "uncalibrated"
        return [
            mode
            for mode in self.modes
            if mode == "site" or (mode == "branch" and calibrated)
        ]

    def data(self) -> pd.DataFrame:
        """Estimate the densities of the window values.

        Returns:
            One row per point of a density curve, with the columns `mode`,
            `window_size`, `set` (the name of the sample set), `x` (the
            value of the statistic, or its Z score) and `y` (the
            density). Sets and combinations without a density have no
            rows.

        Raises:
            ValueError: If there is no tree sequence, no sample set to
                draw, two sample sets have the same name, or `accessible`
                is not valid for the sequence.
        """
        sets = self._shown_labelled()
        if self.ts is None or not sets:
            raise ValueError("A tree sequence and a sample set are needed")
        merged = self._merged_accessible()
        return window_densities(
            self._masked_ts(merged),
            sets,
            stat=self.statistic,
            modes=self._available_modes(),
            window_sizes=sorted(self.window_sizes),
            z_transform=self.z_transform,
            accessible=merged,
            masked=True,
        )

    def _recolor(self) -> bool:
        if self.grid is None:
            return False
        self.grid.colors = self._label_colors()
        return True

    def _label_colors(self) -> dict[str, str]:
        """Return the colour of each shown set, by its name.

        A set that `colors` has no colour for gets the default colour of its
        place among all the sample sets, so that excluding a set does not
        change the colours of the others. A set without nodes is not drawn
        and has no colour here.
        """
        colors = {}
        for place, (key, nodes) in enumerate(self.sample_sets.items()):
            if key in self.excluded or not nodes:
                continue
            name = self._name_of(key)
            colors[name] = self.colors.get(
                name, DEFAULT_COLORS[place % len(DEFAULT_COLORS)]
            )
        return colors

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        self._refresh_exclusion()
        self.grid = None
        sets = self._shown_labelled()  # refuse equal names, whatever is drawn
        message = self._why_nothing_is_drawn(sets)
        if message:
            return [pn.pane.Markdown(message)]
        table = self.data()
        if table.empty:
            return [pn.pane.Markdown(NO_DENSITY_TEXT)]
        table["window"] = [
            window_size_label(size) for size in table["window_size"]
        ]
        self.grid = DensityGrid(
            width=self.panel_width,
            height=self.panel_height,
            data=table,
            row="mode",
            column="window",
            group="set",
            rows=self._available_modes(),
            columns=list(
                dict.fromkeys(
                    window_size_label(size)
                    for size in sorted(self.window_sizes)
                )
            ),
            xlabel=f"{self.statistic} (Z score)"
            if self.z_transform
            else self.statistic,
            colors=self._label_colors(),
        )
        text = DENSITY_TEXT
        if self.accessible is not None:
            text += f" {self._accessible_text()}"
        if self.z_transform:
            text += Z_TEXT
        return [self.grid, pn.pane.Markdown(text)]

    def _why_nothing_is_drawn(self, sets: dict) -> str:
        """Return the message to show instead of the plot, or ''."""
        if self.ts is None or not self.sample_sets:
            return NO_PLOT_TEXT
        if not sets:
            return "**Every sample set is excluded.**"
        if not self._available_modes():
            return NO_MODE_TEXT
        if not self.window_sizes:
            return NO_SIZE_TEXT
        return ""
