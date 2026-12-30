"""Windowed population genetic statistics along the genome."""

import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import param
import tskit
from bokeh.models import Range, Range1d
from holoviews.plotting.util import process_cmap

from tseda.compute import (
    accessibility_summary,
    assign_lanes,
    check_accessible,
    mask_inaccessible,
    outlier_windows,
    sample_set_pairs,
    violin_outlines,
    windowed_pairwise_stat,
    windowed_stat,
    windows_from_size,
    zscore,
)
from tseda.widgets import (
    AnnotationTrack,
    HasHeight,
    HasLegendPosition,
    HasTitle,
    WindowedBoxplots,
    WindowedCurves,
)
from tseda.widgets.annotation_track import check_annotations
from tseda.widgets.boxplot import DEFAULT_COLORS, PANEL_WIDTH

from ._base import SampleSetsPlot
from ._checks import check_unique_names
from ._exclude import ExcludesSampleSets

WINDOW_TEXT = (
    "The curves show the value in windows along the genome (the x axis is "
    "the start of the window, in base pairs; the window size and whether to "
    "use sites or branches are set in the options). The panel beside the "
    "curves shows how the window values of each curve are distributed: as "
    "boxes (the median, the quartiles, the whiskers and the outliers), as "
    "violins (the density of the values) or both, as set in the options."
)

ONEWAY_FIG_TEXT = {
    "Tajimas_D": (
        "**Oneway Tajimas_D plot** - Tajima's D of each sample set. D "
        "compares the nucleotide diversity with the number of segregating "
        "sites. It is close to 0 when the data fit a neutral population of "
        "constant size, negative when there are more rare variants than "
        "that (for example after a population expansion or a selective "
        "sweep) and positive when there are fewer (for example after a "
        "bottleneck, or with population structure). " + WINDOW_TEXT
    ),
    "diversity": (
        "**Oneway Diversity plot** - The nucleotide diversity of each "
        "sample set: the mean number of differences per base pair between "
        "two samples of the set. " + WINDOW_TEXT
    ),
}

MULTIWAY_FIG_TEXT = {
    "Fst": (
        "**Multiway Fst plot** - Fst between the chosen pairs of sample "
        "sets (labelled `<set>-<set>`), one curve and one box per pair. "
        "Fst measures how much of the genetic variation lies between the "
        "two sets: 0 means that they are not differentiated and 1 that "
        "they are fully differentiated. " + WINDOW_TEXT
    ),
    "divergence": (
        "**Multiway divergence plot** - The divergence between the chosen "
        "pairs of sample sets (labelled `<set>-<set>`), one curve and one "
        "box per pair: the mean number of differences per base pair "
        "between a sample of the first set and a sample of the second. "
        + WINDOW_TEXT
    ),
}

COLORMAPS = {
    cm.name: cm
    for cm in hv.plotting.util.list_cmaps(
        records=True, category="Categorical", reverse=False
    )
    if cm.name.startswith("glasbey")
}

# Space left and right of the plot area of the curves and the track, so that
# their axes line up (the curves have tick labels and a legend there).
BORDER_LEFT = 100
BORDER_RIGHT = 20

PANE_MARGIN = 10

OUTLIER_TEXT = (
    "Stars mark empirical outliers: windows below the {low:g}th or above "
    "the {high:g}th percentile of the values of their own curve along the "
    "genome. This describes the distribution only; it is not a test of "
    "significance."
)

PER_BASE_STATS = ("diversity", "divergence")
"""Statistics that are divided by the accessible length of a window."""

Z_TEXT = (
    "The values are Z scores: each curve has its own mean subtracted and is "
    "divided by its own standard deviation (over the windows), so a value of "
    "3 is three standard deviations above the mean of that curve. A curve "
    "whose windows are all equal has no Z score and shows no values."
)


def shared_y_range(data, padding: float = 0.05) -> Range1d:
    """Return a y range that fits all the values of `data`, with some room.

    Args:
        data: Statistic values; NaN are ignored.
        padding: Fraction of the span to add above and below.

    Returns:
        A range to give to several plots, to link their y axes.
    """
    values = data.to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return Range1d(start=0, end=1)
    low, high = values.min(), values.max()
    margin = (high - low) * padding or max(abs(high), 1.0) * padding
    return Range1d(start=low - margin, end=high + margin)


def outlier_note(tail_percent: float) -> pn.pane.Markdown:
    """Explain what the stars on the curves mean.

    Args:
        tail_percent: Percent of the windows in each tail that are marked.

    Returns:
        Text pane naming the percentiles and saying this is no
        significance test.
    """
    text = OUTLIER_TEXT.format(low=tail_percent, high=100 - tail_percent)
    return pn.pane.Markdown(text)


def track_above(annotations, x_range) -> AnnotationTrack:
    """Make the gene track that goes above the curves.

    Args:
        annotations: Table with the columns `start` and `end`, and
            optionally `name`, `strand` and `note`.
        x_range: The x range that the track shares with the curves.

    Returns:
        The `AnnotationTrack`, with the borders that line it up with the
        curves.
    """
    table = annotations.assign(lane=assign_lanes(annotations))
    return AnnotationTrack(
        annotations=table,
        x_range=x_range,
        show_xaxis=False,
        border_left=BORDER_LEFT,
        border_right=BORDER_RIGHT,
    )


def curves_and_boxplots(
    data,
    colors,
    ylabel,
    marked=None,
    annotations=None,
    length=None,
    x_range=None,
    distribution="box",
    height=400,
    distribution_width=PANEL_WIDTH,
    legend_position="bottom",
    title="",
) -> pn.viewable.Viewable:
    """Show windowed curves with a boxplot of their values beside them.

    The two plots share the y axis, so that zooming or panning one does the
    same in the other.

    Args:
        data: One row per window and one column per curve.
        colors: Colour of each column, by column name.
        ylabel: Label of the y axis of the curves.
        marked: Optional boolean table like `data`; `True` windows get a
            star on their curve.
        annotations: Optional table of genes or regions (columns `start`
            and `end`, optionally `name`, `strand`, `note`). If it has
            rows, a track with the features is drawn above the curves, with
            the same x axis and lined up with them.
        length: Length of the sequence, for the x range of the curves and
            the track when there are annotations and no `x_range`.
        x_range: Optional Bokeh range for the x axis of the curves (and the
            track). Give the same range to several plots to link their x
            axes. By default the curves have their own range; with
            annotations a range from 0 to `length`.
        distribution: What the panel beside the curves shows: `"box"`
            (boxes), `"violin"` (violins, the density of the values) or
            `"both"`, or `"none"` (no panel, so the curves take the whole
            width). The panel has the same width for any number of curves.
        height: Height in pixels of the curves and the panel.
        distribution_width: Width in pixels of the panel beside the curves.
        legend_position: Where to place the legend of the curves. With
            annotations use "top", "bottom", "inside" or "none": a legend
            on the left or right narrows the plot area of the curves,
            which then no longer lines up with the track.
        title: Title of the curves; none by default.

    Returns:
        Row with the curves, which take most of the width, and the boxplot;
        with annotations a column with the track above that row.
    """
    y_range = shared_y_range(data)
    curve_options = {
        "data": data,
        "colors": colors,
        "ylabel": ylabel,
        "y_range": y_range,
        "marked": marked,
        "legend_position": legend_position,
        "title": title,
        "height": height,
    }
    track = None
    if annotations is not None and len(annotations) > 0:
        if x_range is None:
            end = (
                length
                if length is not None
                else max(
                    float(data.index.max()), float(annotations["end"].max())
                )
            )
            x_range = Range1d(start=0, end=end)
        track = track_above(annotations, x_range)
        curve_options["border_left"] = BORDER_LEFT
        curve_options["border_right"] = BORDER_RIGHT
    if x_range is not None:
        curve_options["x_range"] = x_range
    curves = WindowedCurves(**curve_options)
    if distribution == "none":
        return _curves_alone(curves, track)
    violins = None
    if distribution in ("violin", "both"):
        violins = violin_outlines(data)
    boxes = WindowedBoxplots(
        data=data,
        colors=colors,
        y_range=y_range,
        show_boxes=distribution != "violin",
        violins=violins,
        height=height,
        width=distribution_width,
    )
    row = pn.Row(curves, boxes, sizing_mode="stretch_width")
    if track is None:
        return row
    # The curves and the boxplot are panes with Panel's default margin of
    # 10 pixels. The track gets the same space to its left and, to its
    # right, the width of the boxplot and the margins around it, so that it
    # is as wide as the curves.
    left = pn.Spacer(width=PANE_MARGIN, height=0)
    right = pn.Spacer(width=distribution_width + 3 * PANE_MARGIN, height=0)
    return pn.Column(
        pn.Row(left, track, right, sizing_mode="stretch_width"),
        row,
        sizing_mode="stretch_width",
    )


def _curves_alone(curves, track) -> pn.viewable.Viewable:
    """Lay out the curves without a panel beside them, below the track.

    The curves are a pane with Panel's default margin of 10 pixels, so the
    track gets the same space on both sides to be as wide as the curves.
    """
    row = pn.Row(curves, sizing_mode="stretch_width")
    if track is None:
        return row
    left = pn.Spacer(width=PANE_MARGIN, height=0)
    right = pn.Spacer(width=PANE_MARGIN, height=0)
    return pn.Column(
        pn.Row(left, track, right, sizing_mode="stretch_width"),
        row,
        sizing_mode="stretch_width",
    )


def put_back_pairs_that_are_away(
    old: list[tuple], shown: list[tuple], available: set[frozenset]
) -> list[tuple]:
    """Add the chosen pairs that are away to the pairs the widget shows.

    A pair of a set that is taken away is not shown, but stays chosen. It
    is put right after the nearest pair before it in `old` that is still
    chosen, or first if there is none, so that it comes back in its place
    (and with the colour of its place) however the other choices changed.

    Args:
        old: The chosen pairs before the change, in order.
        shown: The chosen pairs after the change, as the widget has them.
        available: The pairs, as sets of two keys, that the widget offers.

    Returns:
        The chosen pairs: those in `shown`, and those of `old` that are
        not available.

    Examples:
        >>> old = [("A", "C"), ("A", "B"), ("C", "D")]
        >>> available = {frozenset(("A", "C")), frozenset(("C", "D"))}
        >>> put_back_pairs_that_are_away(old, [("C", "D")], available)
        [('A', 'B'), ('C', 'D')]
        >>> both = [("A", "C"), ("C", "D")]
        >>> put_back_pairs_that_are_away(old, both, available)
        [('A', 'C'), ('A', 'B'), ('C', 'D')]
    """
    chosen = list(shown)
    for place, pair in enumerate(old):
        if frozenset(pair) in available:
            continue
        keys = [frozenset(other) for other in chosen]
        position = 0
        for before in reversed(old[:place]):
            if frozenset(before) in keys:
                position = keys.index(frozenset(before)) + 1
                break
        chosen.insert(position, pair)
    return chosen


class _Annotations(param.DataFrame):
    """A data frame parameter that refuses tables that cannot be drawn.

    Checking when the value is set keeps the previous table if the new one
    is refused.
    """

    def _validate(self, val) -> None:
        super()._validate(val)
        if val is None or len(val) == 0:
            return
        # Checked before the lanes are made, as comparing missing values
        # raises `TypeError` for some column types.
        incomplete = [
            c for c in ("start", "end") if c in val and val[c].isna().any()
        ]
        if incomplete:
            raise ValueError(f"The columns {incomplete} have missing values")
        check_annotations(val.assign(lane=assign_lanes(val)))


class _WindowedStatsPlot(
    HasHeight, HasLegendPosition, HasTitle, SampleSetsPlot
):
    """What the one-way and the multiway plot have in common.

    Holds the tree sequence, the sample sets and their names, the options
    that both plots have (mode, window size, outlier stars), and redraws the
    plot when one of them changes. A subclass adds its statistic, its other
    options and `_build`, which makes the contents of the plot.
    """

    _watched = (
        "mode",
        "window_size",
        "mark_outliers",
        "outlier_tail",
        "z_transform",
        "annotations",
        "accessible",
        "x_range",
        "distribution",
        "height",
        "distribution_width",
        "legend_position",
        "title",
    )

    sample_sets = param.Dict(
        default={},
        doc=(
            "Sample set key mapped to the list of its sample node ids; "
            "the plot shows these sets, in this order. Assigning the same "
            "sets in another order does not redraw (a dict equals another "
            "with the same items); call `param.trigger('sample_sets')` "
            "for that."
        ),
    )
    names = param.Dict(
        default={},
        doc=(
            "Sample set key mapped to its name, which labels the curve. "
            "A key without a name is labelled by the key itself. The "
            "sample sets must have different names; the plot raises "
            "`ValueError` otherwise."
        ),
    )
    mode = param.Selector(
        objects=["site"],
        default="site",
        check_on_set=False,
        doc=(
            "Calculate the statistic on sites or on branches. Branch "
            "mode is only available for calibrated trees; for other "
            "trees the mode goes back to `site`. It is not checked when "
            "set, so that `ts` and `mode` can be changed together."
        ),
    )
    window_size = param.Integer(
        default=10000, bounds=(1, None), doc="Size of window"
    )
    mark_outliers = param.Boolean(
        default=False,
        doc="Mark windows in the tails of the distribution with a star.",
    )
    outlier_tail = param.Number(
        label="Outlier tail (%)",
        default=2.5,
        bounds=(0.1, 10),
        step=0.1,
        doc="Percent of the windows in each tail that are marked.",
    )

    z_transform = param.Boolean(
        label="Z-transform",
        default=False,
        doc=(
            "Show each curve as a Z score: its values minus their mean, "
            "divided by their standard deviation. The curves, the boxes and "
            "the violins then show the Z scores. The outlier stars are "
            "chosen from the original values, so they mark the same "
            "windows as without the transform."
        ),
    )

    distribution = param.Selector(
        objects=["box", "violin", "both", "none"],
        default="box",
        doc=(
            "What the panel beside the curves shows for each curve: a box "
            "(median, quartiles, whiskers, outliers), a violin (the "
            "density of the window values), both, or `none` for no panel."
        ),
    )
    height = param.Integer(
        doc="Height in pixels of the curves and of the panel beside them."
    )
    distribution_width = param.Integer(
        default=PANEL_WIDTH,
        bounds=(50, None),
        doc=(
            "Width in pixels of the panel beside the curves; the curves "
            "take the rest of the width."
        ),
    )
    legend_position = param.Selector(
        default="bottom",
        doc=(
            "Where to place the legend of the curves. With `annotations` "
            "use top, bottom, inside or none: a legend on the left or right "
            "narrows the plot area of the curves, which then no longer "
            "lines up with the track."
        ),
    )
    title = param.String(doc="Title of the curves.")

    annotations = _Annotations(
        default=None,
        doc=(
            "Genes or regions to show in a track above the curves: a "
            "table with the columns `start` and `end` (base pairs, like "
            "tskit positions) and optionally `name`, `strand` and `note`, "
            "for example from `tseda.compute.read_annotations`. By default "
            "there is no track. A table that cannot be drawn is refused "
            "with a `ValueError` when it is assigned."
        ),
    )

    accessible = param.DataFrame(
        default=None,
        doc=(
            "The accessible part of the genome: a table with the columns "
            "`start` and `end` (base pairs, like tskit positions), for "
            "example from `tseda.compute.read_accessible`. Sites and trees "
            "in the rest are left out. Diversity and divergence are then "
            "per accessible base pair in each window; the other "
            "statistics are ratios or means over what is accessible. A "
            "window without accessible sequence has no value. By default "
            "all of the sequence is used. The table is checked when the "
            "plot is drawn: one that is empty, has an interval that does "
            "not end after it starts or lies outside the sequence raises "
            "`ValueError`. Assign a new table; changing one in place does "
            "not redraw."
        ),
    )

    x_range = param.ClassSelector(
        class_=Range,
        default=None,
        doc=(
            "Bokeh range of the x axis of the curves (and the gene track). "
            "Give the same range to several plots to link their x axes: "
            "zooming or panning one does the same in the others. By "
            "default the plot has its own range."
        ),
    )

    def __init__(self, **params):
        """Create the plot and draw it.

        Raises:
            ValueError: If `mode` is not available for the trees.
        """
        super().__init__(**params)

    def _setup(self) -> None:
        """Offer the modes and refuse one that does not fit the trees."""
        self._masked_cache = None
        requested = self.mode
        self._offer_modes()
        if requested not in self.param.mode.objects:
            raise ValueError(
                f"Mode {requested!r} is not available for these trees; "
                f"use one of {self.param.mode.objects}"
            )

    def _redraw(self) -> None:
        self._check_names()
        super()._redraw()

    def _check_names(self) -> None:
        """Check the names of the sample sets, also if nothing is drawn.

        Raises:
            ValueError: If two sample sets have the same name.
        """
        keys = list(self.sample_sets)
        check_unique_names(keys, [self._name_of(key) for key in keys])

    def _offer_modes(self) -> None:
        """Offer branch mode only if the trees are calibrated."""
        calibrated = (
            self.ts is not None and self.ts.time_units != "uncalibrated"
        )
        self.param.mode.objects = (
            ["branch", "site"] if calibrated else ["site"]
        )

    def _fix_mode(self) -> bool:
        """Go back to site mode if the mode does not fit the trees.

        Returns:
            Whether the mode was changed (which redraws the plot).
        """
        self._offer_modes()
        if self.mode in self.param.mode.objects:
            return False
        self.mode = "site"
        return True

    def _update(self, *events) -> None:
        """Redraw after a change; one call serves a batched update."""
        if self._fix_mode():
            return  # setting the mode has redrawn the plot
        self._redraw()

    def _outliers(self, data: pd.DataFrame) -> tuple:
        """Return the windows to mark and the note that explains the stars.

        Both are empty if marking is off.
        """
        if not self.mark_outliers:
            return None, []
        marked = outlier_windows(data, tail=self.outlier_tail / 100)
        return marked, [outlier_note(self.outlier_tail)]

    def _transformed(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return `data`, as Z scores if `z_transform` is on."""
        return zscore(data) if self.z_transform else data

    def _ylabel(self) -> str:
        """Return the label of the y axis."""
        if self.z_transform:
            return f"{self.statistic} (Z score)"
        return self.statistic

    def _merged_accessible(self) -> np.ndarray | None:
        """Return the checked accessible intervals, or `None` if all count.

        Raises:
            ValueError: If the intervals are not valid for the sequence.
        """
        if self.accessible is None or self.ts is None:
            return None
        return check_accessible(self.ts, self.accessible)

    def _masked_ts(self, merged: np.ndarray | None) -> tskit.TreeSequence:
        """Return the tree sequence without its inaccessible part.

        It is made once for the same tree sequence and intervals, so a
        change of any other option does not mask again.
        """
        if merged is None:
            return self.ts
        cached = self._masked_cache
        if (
            cached is None
            or cached[0] is not self.ts
            or not np.array_equal(cached[1], merged)
        ):
            masked = mask_inaccessible(self.ts, merged)
            self._masked_cache = (self.ts, merged, masked)
        return self._masked_cache[2]

    def accessibility(self) -> pd.DataFrame | None:
        """Count the accessible bases and sites of each window.

        Returns:
            One row per window of the plot, indexed by window start, with
            the columns of `tseda.compute.accessibility_summary`; `None` if
            there is no tree sequence or `accessible` is not set.

        Raises:
            ValueError: If `accessible` is not valid for the sequence.
        """
        merged = self._merged_accessible()
        if merged is None:
            return None
        return accessibility_summary(
            self.ts, merged, windows_from_size(self.ts, self.window_size)
        )

    def _accessible_text(self) -> str:
        """Say that the inaccessible part is left out, and how much it is."""
        merged = self._merged_accessible()
        if merged is None:
            return ""
        total = accessibility_summary(self.ts, merged).iloc[0]
        text = (
            "Only the accessible part of the sequence is used: sites and "
            "trees in the rest are left out"
        )
        if self.statistic in PER_BASE_STATS:
            text += (
                ", and the values are per accessible base pair of each window"
            )
        text += (
            f". {100 * total.accessible_fraction:.0f}% of the sequence "
            f"({total.accessible_length:,.0f} of {total.length:,.0f} base "
            "pairs) is accessible"
        )
        if total.sites > 0:
            text += (
                f", and {total.accessible_sites:,.0f} of {total.sites:,.0f} "
                "sites"
            )
        return text + ". A window without accessible sequence has no value."

    def _caption(self, text: str) -> pn.pane.Markdown:
        """Return the caption, with the notes on the options that change it.

        The notes say that Z scores are shown and that only the accessible
        part is used, if so.
        """
        if self.accessible is not None:
            text = f"{text} {self._accessible_text()}"
        if self.z_transform:
            text = f"{text} {Z_TEXT}"
        return pn.pane.Markdown(text)


class OnewayStatsPlot(ExcludesSampleSets, _WindowedStatsPlot):
    """Plot a one-way statistic of sample sets along the genome.

    Shows one curve and one box per sample set, in the colour of the set.
    The plot is made once and updated: assign to a parameter (or use
    `param.update` for several at once) and it redraws, whether the
    parameter is changed in code or with the widgets of `controls`.
    Assign a new dict to `sample_sets`, `names` or `colors`; changing one
    in place does not redraw.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(8).tree_sequence
        >>> plot = OnewayStatsPlot(
        ...     ts=ts,
        ...     sample_sets={"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]},
        ...     window_size=1,
        ... )
        >>> plot.data().shape
        (1, 2)
    """

    _watched = ("colors", "statistic")

    colors = param.Dict(
        default={},
        doc=(
            "Mapping from sample set name to colour. Names without an "
            "entry get a colour from a default palette."
        ),
    )
    statistic = param.Selector(
        objects=["Tajimas_D", "diversity"],
        default="diversity",
        doc="Statistic. Names correspond to tskit method names.",
    )

    def _setup(self) -> None:
        super()._setup()
        self._setup_exclusion()

    def _before_build(self) -> None:
        self._refresh_exclusion()

    @property
    def controls(self) -> pn.Column:
        """The widgets of the options, with the choice of sets to exclude."""
        options = pn.Param(
            self,
            parameters=[
                "mode",
                "statistic",
                "window_size",
                "z_transform",
                "mark_outliers",
                "outlier_tail",
                "distribution",
            ],
            show_name=False,
            margin=0,
            sizing_mode="stretch_width",
        )
        return self._assemble(options, self.exclude, choosers=[self.exclude])

    def data(self) -> pd.DataFrame:
        """Compute the statistic of each sample set in windows.

        Returns:
            One row per window, indexed by window start, and one column per
            sample set, named by `names`. With `z_transform` the values
            are Z scores (see `tseda.compute.zscore`).

        Raises:
            ValueError: If there is no tree sequence, no sample set or
                every sample set is excluded, or if two sample sets have
                the same name.
        """
        return self._transformed(self._raw_data())

    def _raw_data(self) -> pd.DataFrame:
        """Compute the statistic, before any Z-transform."""
        self._check_names()
        if self.ts is None or len(self.sample_sets) == 0:
            raise ValueError("A tree sequence and a sample set are needed")
        shown = self.shown_sample_sets()
        if len(shown) == 0:
            raise ValueError("Every sample set is excluded")
        merged = self._merged_accessible()
        data = windowed_stat(
            self._masked_ts(merged),
            shown,
            stat=self.statistic,
            windows=windows_from_size(self.ts, self.window_size),
            mode=self.mode,
            accessible=merged,
            masked=True,
        )
        data.columns = self._names_of(data.columns)
        return data

    def _names_of(self, keys) -> list[str]:
        return [self._name_of(key) for key in keys]

    def _label_colors(self) -> dict[str, str]:
        """Return the colour of each shown set, by its name.

        A set that `colors` has no colour for gets the default colour of its
        place among all the sample sets, so that taking a set away does not
        change the colours of the others, and curves and boxes agree.
        """
        colors = {}
        for place, key in enumerate(self.sample_sets):
            if key in self.excluded:
                continue
            name = self._name_of(key)
            colors[name] = self.colors.get(
                name, DEFAULT_COLORS[place % len(DEFAULT_COLORS)]
            )
        return colors

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        if self.ts is None or len(self.sample_sets) == 0:
            return [
                pn.pane.Markdown("**Give a sample set to see this plot.**")
            ]
        if len(self.shown_sample_sets()) == 0:
            return [pn.pane.Markdown("**Every sample set is excluded.**")]
        raw = self._raw_data()
        data = self._transformed(raw)
        marked, notes = self._outliers(raw)
        plots = curves_and_boxplots(
            data,
            self._label_colors(),
            self._ylabel(),
            marked,
            self.annotations,
            self.ts.sequence_length,
            self.x_range,
            self.distribution,
            self.height,
            self.distribution_width,
            self.legend_position,
            self.title,
        )
        caption = self._caption(self._caption_text())
        return [plots, *notes, caption]

    def _caption_text(self) -> str:
        """Return the text that explains the plot."""
        return ONEWAY_FIG_TEXT[self.statistic]


class MultiwayStatsPlot(_WindowedStatsPlot):
    """Plot a statistic between pairs of sample sets along the genome.

    Shows one curve and one box per chosen pair of sample sets. The pairs
    are chosen with `comparisons`, a multi-choice widget that offers every
    pair of the sample sets by their names (`CHB & YRI`); the value of a
    choice is the pair of sample set keys. Pairs get colours from
    `colormap`, in the order they were chosen. The plot is updated as
    described for `OnewayStatsPlot`; a new choice in `comparisons` redraws
    it too.

    The plot remembers the chosen pairs. The widget shows the chosen pairs
    that are available, so a pair of a set that is taken away is not drawn
    and not shown, and comes back when the set does. A pair is the same
    pair whichever set comes first; a pair set in code keeps its order.

    Attributes:
        comparisons: The widget to choose pairs with. Each plot has its own.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(8).tree_sequence
        >>> plot = MultiwayStatsPlot(
        ...     ts=ts,
        ...     sample_sets={"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]},
        ...     window_size=1,
        ... )
        >>> list(plot.comparisons.options)
        ['a & b']
        >>> plot.comparisons.value = [("a", "b")]
        >>> plot.data().shape
        (1, 1)
    """

    _watched = ("statistic", "colormap")

    statistic = param.Selector(
        objects=["Fst", "divergence"],
        default="Fst",
        doc="Statistic. Names correspond to tskit method names.",
    )
    colormap = param.Selector(
        objects=list(COLORMAPS),
        default="glasbey_dark",
        doc="Holoviews colormap for sample set pairs",
    )

    def _setup(self) -> None:
        super()._setup()
        self._refreshing = False
        self._chosen: list[tuple] = []
        self.comparisons = pn.widgets.MultiChoice(
            name="Comparisons",
            description="Choose pairs of sample sets to compare.",
            value=[],
        )
        self.comparisons.param.watch(self._comparisons_changed, "value")

    def _comparisons_changed(self, event) -> None:
        """Take a choice made in the widget, in code or in the browser.

        The widget only holds the pairs that are available, so the chosen
        pairs that are not available stay chosen, in their place. A pair
        that the edit did not touch keeps its order; a pair that is new or
        changed takes the order the widget gives it.
        """
        if self._refreshing:
            return
        available = {
            frozenset(pair) for pair in self.comparisons.options.values()
        }
        # The widget shows a pair in the order of the current options. A pair
        # the edit left alone keeps the order it was given in.
        stored = {frozenset(pair): pair for pair in self._chosen}
        unchanged = set(event.old)
        shown = [
            stored[frozenset(pair)]
            if pair in unchanged and frozenset(pair) in stored
            else pair
            for pair in event.new
        ]
        self._chosen = put_back_pairs_that_are_away(
            self._chosen, shown, available
        )
        self._redraw()

    def _before_build(self) -> None:
        """Offer the pairs of the current sample sets in `comparisons`.

        The options show the names of the sets; the value of a choice is
        the pair of keys. The widget shows the chosen pairs that are
        available. If a set was renamed, the chosen pairs stay chosen and
        the browser is told their new labels.
        """
        names = {key: self._name_of(key) for key in self.sample_sets}
        options = sample_set_pairs(names)
        relabelled = self._chosen_pairs_are_relabelled(options)
        by_pair = {frozenset(pair): pair for pair in options.values()}
        shown = [
            by_pair[frozenset(pair)]
            for pair in self._chosen
            if frozenset(pair) in by_pair
        ]
        self._refreshing = True
        try:
            self.comparisons.options = options
            self.comparisons.value = shown
            if relabelled:
                # Setting the options does not update the labels the
                # browser holds for the chosen pairs; sending the unchanged
                # value does.
                self.comparisons.param.trigger("value")
        finally:
            self._refreshing = False

    def _chosen_pairs_are_relabelled(self, options: dict) -> bool:
        """Tell whether a chosen pair has another label in `options`.

        A pair is the same pair whichever set comes first.
        """
        old_labels = {
            frozenset(pair): label
            for label, pair in dict(self.comparisons.options).items()
        }
        new_labels = {
            frozenset(pair): label for label, pair in options.items()
        }
        return any(
            frozenset(pair) in old_labels
            and frozenset(pair) in new_labels
            and old_labels[frozenset(pair)] != new_labels[frozenset(pair)]
            for pair in self._chosen
        )

    @property
    def controls(self) -> pn.Column:
        """The widgets of the options, with the choice of pairs."""
        options = pn.Param(
            self,
            parameters=[
                "mode",
                "statistic",
                "window_size",
                "z_transform",
                "mark_outliers",
                "outlier_tail",
                "distribution",
            ],
            show_name=False,
            margin=0,
            sizing_mode="stretch_width",
        )
        colormap = pn.Param(
            self,
            parameters=["colormap"],
            show_name=False,
            margin=0,
            sizing_mode="stretch_width",
        )
        return self._assemble(
            options,
            self.comparisons,
            colormap,
            choosers=[self.comparisons],
        )

    def pairs(self) -> list[tuple]:
        """Return the chosen pairs whose sample sets are in `sample_sets`."""
        return [
            (first, second)
            for first, second in self._chosen
            if first in self.sample_sets and second in self.sample_sets
        ]

    def data(self) -> pd.DataFrame:
        """Compute the statistic of each chosen pair in windows.

        Returns:
            One row per window, indexed by window start, and one column per
            pair, named `<name>-<name>`, in the order the pairs were chosen.
            With `z_transform` the values are Z scores (see
            `tseda.compute.zscore`).

        Raises:
            ValueError: If there is no tree sequence, or no pair of sample
                sets is chosen, if two sample sets have the same name, or
                if two pairs get the same label (the names `a-b` and `c`
                and the names `a` and `b-c` both give `a-b-c`).
        """
        return self._transformed(self._raw_data())

    def _raw_data(self) -> pd.DataFrame:
        """Compute the statistic, before any Z-transform."""
        self._check_names()
        pairs = self.pairs()
        if self.ts is None or not pairs:
            raise ValueError(
                "A tree sequence and a chosen pair of sample sets are needed"
            )
        merged = self._merged_accessible()
        data = windowed_pairwise_stat(
            self._masked_ts(merged),
            self.sample_sets,
            pairs,
            stat=self.statistic,
            windows=windows_from_size(self.ts, self.window_size),
            mode=self.mode,
            accessible=merged,
            masked=True,
        )
        labels = [
            f"{self._name_of(first)}-{self._name_of(second)}"
            for first, second in data.columns
        ]
        if len(set(labels)) != len(labels):
            raise ValueError(
                "Two chosen pairs have the same label; give the sample "
                f"sets names that make different labels: {labels}"
            )
        data.columns = labels
        return data

    def _pair_colors(self, labels: list[str]) -> dict[str, str]:
        """Give each pair the next colour of the colormap.

        The colours are used again if there are more pairs than colours.
        """
        cmap = COLORMAPS[self.colormap]
        colors = process_cmap(cmap.name, provider=cmap.provider)
        return {
            label: colors[i % len(colors)] for i, label in enumerate(labels)
        }

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        if self.ts is None or len(self.sample_sets) < 2:
            return [
                pn.pane.Markdown(
                    "**Give at least two sample sets to see this plot.**"
                )
            ]
        if not self.pairs():
            return [
                pn.pane.Markdown(
                    "**Select which sample sets to compare to see this plot.**"
                )
            ]
        raw = self._raw_data()
        data = self._transformed(raw)
        marked, notes = self._outliers(raw)
        colors = self._pair_colors(list(data.columns))
        plots = curves_and_boxplots(
            data,
            colors,
            self._ylabel(),
            marked,
            self.annotations,
            self.ts.sequence_length,
            self.x_range,
            self.distribution,
            self.height,
            self.distribution_width,
            self.legend_position,
            self.title,
        )
        caption = self._caption(MULTIWAY_FIG_TEXT[self.statistic])
        return [plots, *notes, caption]
