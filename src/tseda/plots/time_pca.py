"""Principal component analysis of the samples in slices of time."""

import pandas as pd
import panel as pn
import param
import tskit

from tseda.compute import TimePCA, time_pca, time_slices
from tseda.compute.pca import _check_breakpoints
from tseda.widgets import HasHeight, HasLegendPosition, HasTitle, Scatter

from ._base import RecolorsInPlace, SampleSetsPlot
from .pca import _label

NO_PLOT_TEXT = (
    "**Give sample sets with at least three samples to see this plot.**"
)
NO_TIME_TEXT = (
    "**The tree sequence has no branches to divide in slices of time.**"
)
NO_VARIANCE_TEXT = "**No variance between the samples in this slice.**"
TIME_PCA_TEXT = (
    "**PCA over time** - Principal components of the genetic relatedness "
    "between the samples, found for each slice of time using only the part "
    "of the branches inside the slice. Each point is a sample, coloured by "
    "sample set, in every slice. Samples that share a lineage in a slice "
    "are at the same point, so points of different sample sets can lie on "
    "top of each other; the points are partly transparent to show this."
)
ALIGNED_TEXT = (
    " The axes of a PCA can flip or rotate from one slice to the next, so "
    "each slice is rotated and reflected to be as close as possible to the "
    "slice before it. The axes are then mixtures of the components of the "
    "slice, and have no percentage of variance."
)
UNALIGNED_TEXT = (
    " Each slice is its own PCA: its axes are not comparable with those of "
    "the other slices, and the percentage on an axis is the share of the "
    "variance of the slice that the component explains."
)
_UNITLESS = (tskit.TIME_UNITS_UNKNOWN, tskit.TIME_UNITS_UNCALIBRATED)


def _time_text(time: float, extra: int = 0) -> str:
    """Return a time with thousands separators, or 4 digits if below 100.

    Args:
        time: The time.
        extra: Digits to add to the usual precision.

    Examples:
        >>> _time_text(13770.4), _time_text(0.2333333), _time_text(0)
        ('13,770', '0.2333', '0')
        >>> _time_text(13770.4, 1), _time_text(0.2333333, 2)
        ('13,770.4', '0.233333')
    """
    if abs(time) >= 100:
        return f"{time:,.{extra}f}"
    return f"{time:.{4 + extra}g}"


def _title_of(ts: tskit.TreeSequence, start: float, end: float) -> str:
    """Return the title of a slice: its times, with the units if known.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> _title_of(ts, 0.0, 1234.5)
        '0 - 1,234'
        >>> tables = ts.dump_tables()
        >>> tables.time_units = "generations"
        >>> _title_of(tables.tree_sequence(), 0.0, 1234.5)
        '0 - 1,234 generations'
    """
    for extra in range(12):
        first, last = _time_text(start, extra), _time_text(end, extra)
        if first != last:
            break
    else:
        # Neighbouring floats: only the shortest text that rounds to each
        # of them tells them apart.
        first, last = repr(float(start)), repr(float(end))
    text = f"{first} - {last}"
    if ts.time_units in _UNITLESS:
        return text
    return f"{text} {ts.time_units}"


class TimePCAPlot(
    RecolorsInPlace,
    HasHeight,
    HasLegendPosition,
    HasTitle,
    SampleSetsPlot,
):
    """Plot the principal components of the samples in slices of time.

    One scatter plot per slice of time, side by side. The points are the
    sample nodes of the sample sets, coloured by set, in every slice; a
    slice uses only the part of the branches inside it, so the plot shows
    how the structure of the samples was, further and further back in time.
    The slices are `num_slices` equal parts of the time from 0 to the
    oldest root, or the intervals between `breakpoints`. With `align` each
    slice is rotated and reflected to be as close as possible to the one
    before it, and the axes, then labelled "Axis 1" and "Axis 2", are shared
    by the slices: zooming one zooms them all (and also those of another
    aligned plot in the same layout, as Panel links axes with the same
    label). Slices that are not aligned zoom alone. A slice without
    variance between the samples, or with fewer components than the chosen
    axes (without alignment), shows a message in place of a plot.

    The plot is made once and updated: assign to a parameter (or use
    `param.update` for several at once) and it redraws. Assign a new dict
    to `sample_sets`, `names` or `colors`; changing one in place does not
    redraw. The principal components are computed again only when the
    sample sets, the slices or an option of the analysis change, not for a
    change of colours or of the options that only draw. New colours alone
    are given to the existing scatter plots.

    Attributes:
        scatters: The `Scatter` widget of each slice, in order of time; a
            slice that shows a message has None.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(8).tree_sequence
        >>> sets = {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}
        >>> plot = TimePCAPlot(ts=ts, sample_sets=sets, num_slices=2)
        >>> plot.data().slices["computed"].tolist()
        [True, True]
        >>> len(plot.scatters)
        2
    """

    _watched = (
        "colors",
        "num_slices",
        "breakpoints",
        "centre",
        "num_components",
        "x_component",
        "y_component",
        "align",
        "columns",
        "alpha",
        "height",
        "title",
        "legend_position",
    )

    colors = param.Dict(
        default={},
        doc=(
            "Mapping from sample set name to colour. Names without an "
            "entry get a colour from a default palette."
        ),
    )
    num_slices = param.Integer(
        default=4,
        bounds=(1, 12),
        label="Slices",
        doc="Number of equal slices of the time from 0 to the oldest root.",
    )
    breakpoints = param.List(
        default=[],
        item_type=(int, float),
        doc=(
            "Times that bound the slices: increasing, at least two, the "
            "first not negative. If given, they replace `num_slices`."
        ),
    )
    centre = param.Boolean(
        default=True,
        doc="Centre the relatedness matrix before the decomposition.",
    )
    num_components = param.Integer(
        default=4,
        bounds=(2, 20),
        label="Components",
        doc=(
            "Number of components to compute; at most one less than the "
            "number of samples."
        ),
    )
    x_component = param.Integer(
        default=1,
        bounds=(1, 20),
        label="x component",
        doc="Component on the x axis, counted from 1.",
    )
    y_component = param.Integer(
        default=2,
        bounds=(1, 20),
        label="y component",
        doc="Component on the y axis, counted from 1.",
    )
    align = param.Boolean(
        default=True,
        doc=(
            "Rotate and reflect each slice to be close to the one before "
            "it, and share the axes between the slices."
        ),
    )
    columns = param.Integer(
        default=2,
        bounds=(1, 6),
        doc="Number of slices side by side.",
    )
    alpha = param.Number(
        default=0.6,
        bounds=(0.0, 1.0),
        doc="Opacity of the points; below 1 points on top of each other mix.",
    )
    height = param.Integer(
        default=300, doc="Height in pixels of the plot of one slice."
    )

    def _setup(self) -> None:
        self.scatters: list[Scatter | None] = []
        self._cache: tuple[tuple, TimePCA] | None = None

    @property
    def controls(self) -> pn.Column:
        """The widgets of the options: slices, components and layout."""
        return self._assemble(
            pn.Param(
                self,
                parameters=[
                    "num_slices",
                    "breakpoints",
                    "centre",
                    "num_components",
                    "x_component",
                    "y_component",
                    "align",
                    "columns",
                    "alpha",
                ],
                show_name=False,
                margin=0,
                sizing_mode="stretch_width",
            )
        )

    def _recolor(self) -> bool:
        drawn = [scatter for scatter in self.scatters if scatter is not None]
        for scatter in drawn:
            scatter.colors = self.colors
        return bool(drawn)

    def _times(self) -> list[float]:
        """Return the times that bound the slices."""
        if self.breakpoints:
            return [float(time) for time in self.breakpoints]
        return time_slices(self.ts, self.num_slices).tolist()

    def _analysis(self) -> TimePCA:
        """Return the PCA of the slices, computed again only if needed."""
        sample_sets = self._populated()
        labels = self._labels(sample_sets)
        named = dict(zip(labels, sample_sets.values(), strict=True))
        times = self._times()
        key = (
            self.ts,
            tuple((name, tuple(nodes)) for name, nodes in named.items()),
            tuple(times),
            self.centre,
            self.num_components,
            self.align,
        )
        if self._cache is None or self._cache[0] != key:
            result = time_pca(
                self.ts,
                named,
                times,
                num_components=self.num_components,
                centre=self.centre,
                align=self.align,
            )
            self._cache = (key, result)
        return self._cache[1]

    def data(self) -> TimePCA:
        """Compute the principal components of the samples in the slices.

        Returns:
            The `TimePCA` of the sample sets, named by their names, in the
            slices of the plot, see `tseda.compute.time_pca`.

        Raises:
            ValueError: If there is no tree sequence, fewer than two
                samples, a node in two sample sets, a node that is not a
                sample, two sample sets with the same name, or
                `breakpoints` that are not increasing.
        """
        if self.ts is None:
            raise ValueError("A tree sequence is needed")
        return self._analysis()

    def _has_samples(self) -> bool:
        sets = self._populated()
        # Refuse what is invalid, whatever is drawn.
        self._labels(sets)
        nodes = [node for members in sets.values() for node in members]
        if len(set(nodes)) != len(nodes):
            raise ValueError("A node may be in only one sample set, once")
        if self.breakpoints:
            _check_breakpoints(self.breakpoints)
        return self.ts is not None and sum(map(len, sets.values())) >= 3

    def _slice_data(
        self, result: TimePCA, number: int, x_name: str, y_name: str
    ) -> pd.DataFrame:
        """Return the points of one slice, with the columns to draw."""
        rows = result.scores[result.scores["slice"] == number]
        nodes = rows.index.to_numpy()
        return pd.DataFrame(
            {
                x_name: rows[f"PC{self.x_component}"].to_numpy(),
                y_name: rows[f"PC{self.y_component}"].to_numpy(),
                "set": rows["set"].to_numpy(),
                "node": nodes,
                "individual": self.ts.nodes_individual[nodes],
            }
        )

    def _panel(self, result: TimePCA, number: int):
        """Return the panel of one slice and its scatter plot, or None."""
        row = result.slices.loc[number]
        title = _title_of(self.ts, row["start"], row["end"])
        message = None
        if not row["computed"]:
            message = NO_VARIANCE_TEXT
        elif (
            not self.align
            and max(self.x_component, self.y_component)
            > (row["num_components"])
        ):
            count = int(row["num_components"])
            message = (
                f"**Only {count} component{'s' if count != 1 else ''} in "
                "this slice.**"
            )
        if message is not None:
            return (
                pn.Column(
                    pn.pane.Markdown(f"**{title}**"),
                    pn.pane.Markdown(message, height=self.height),
                    margin=0,
                ),
                None,
            )
        if self.align:
            names = (
                f"axis{self.x_component}",
                f"axis{self.y_component}",
            )
            labels = (
                f"Axis {self.x_component} (aligned)",
                f"Axis {self.y_component} (aligned)",
            )
        else:
            shares = result.explained.loc[number].to_numpy()
            names = (
                f"pc{self.x_component}_{number}",
                f"pc{self.y_component}_{number}",
            )
            labels = (
                _label(self.x_component, shares),
                _label(self.y_component, shares),
            )
        scatter = Scatter(
            data=self._slice_data(result, number, *names),
            x=names[0],
            y=names[1],
            xlabel=labels[0],
            ylabel=labels[1],
            group="set",
            grouplabel="Sample set",
            hover=["node", "individual"],
            colors=self.colors,
            height=self.height,
            title=title,
            legend_position=self.legend_position,
            alpha=self.alpha,
            # Panel shares the range of axes with the same label. Aligned
            # slices are to share theirs; slices that are not aligned are
            # independent, even if two have the same label.
            linked_axes=self.align,
        )
        return scatter, scatter

    def _caption(self, result: TimePCA) -> str:
        """Return the text under the plots: what they show, and shares."""
        text = TIME_PCA_TEXT + (ALIGNED_TEXT if self.align else UNALIGNED_TEXT)
        lines = []
        for number, shares in result.explained.iterrows():
            row = result.slices.loc[number]
            title = _title_of(self.ts, row["start"], row["end"])
            parts = ", ".join(
                f"{name} {100 * share:.1f}%" for name, share in shares.items()
            )
            lines.append(f"- {title}: {parts}")
        if not lines:
            return text
        heading = (
            "Variance explained by the components of each slice"
            + (" (before the alignment)" if self.align else "")
            + ":"
        )
        return text + "\n\n" + heading + "\n\n" + "\n".join(lines)

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        self.scatters = []
        if not self._has_samples():
            return [pn.pane.Markdown(NO_PLOT_TEXT)]
        try:
            result = self._analysis()
        except ValueError as error:
            if not self.breakpoints and "no time" in str(error):
                return [pn.pane.Markdown(NO_TIME_TEXT)]
            raise
        computed = len(result.explained.columns)
        if max(self.x_component, self.y_component) > computed:
            return [
                pn.pane.Markdown(
                    f"**Choose components up to {computed}**, the number "
                    "that was computed."
                )
            ]
        panels = []
        for number in result.slices.index:
            panel, scatter = self._panel(result, number)
            panels.append(panel)
            self.scatters.append(scatter)
        grid = pn.GridBox(
            *panels, ncols=self.columns, sizing_mode="stretch_width"
        )
        contents = [grid]
        if self.title:
            contents.insert(0, pn.pane.Markdown(f"**{self.title}**"))
        contents.append(
            pn.pane.Markdown(
                self._caption(result), sizing_mode="stretch_width"
            )
        )
        return contents
