"""Windowed population genetic statistics along the genome."""

import numpy as np
import pandas as pd
import panel as pn
import param
import tskit
from bokeh.models import Range1d
from panel.viewable import Viewer

from tseda.compute import (
    outlier_windows,
    windowed_stat,
    windows_from_size,
)
from tseda.widgets import WindowedBoxplots, WindowedCurves

ONEWAY_FIG_TEXT = {
    "Tajimas_D": "**Oneway Tajimas_D plot** - Lorem Ipsum",
    "diversity": "**Oneway Diversity plot** - Lorem Ipsum",
}

OUTLIER_TEXT = (
    "Stars mark empirical outliers: windows below the {low:g}th or above "
    "the {high:g}th percentile of the values of their own curve along the "
    "genome. This describes the distribution only; it is not a test of "
    "significance."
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


def curves_and_boxplots(data, colors, ylabel, marked=None) -> pn.Row:
    """Show windowed curves with a boxplot of their values beside them.

    The two plots share the y axis, so that zooming or panning one does the
    same in the other.

    Args:
        data: One row per window and one column per curve.
        colors: Colour of each column, by column name.
        ylabel: Label of the y axis of the curves.
        marked: Optional boolean table like `data`; `True` windows get a
            star on their curve.

    Returns:
        Row with the curves, which take most of the width, and the boxplot.
    """
    y_range = shared_y_range(data)
    curves = WindowedCurves(
        data=data,
        colors=colors,
        ylabel=ylabel,
        y_range=y_range,
        marked=marked,
    )
    boxes = WindowedBoxplots(data=data, colors=colors, y_range=y_range)
    return pn.Row(curves, boxes, sizing_mode="stretch_width")


class OnewayStatsPlot(Viewer):
    """Plot a one-way statistic of sample sets along the genome.

    Shows one curve and one box per sample set, in the colour of the set.
    The plot is made once and updated: assign to a parameter (or use
    `param.update` for several at once) and it redraws, whether the
    parameter is changed in code or with the widgets of `controls`.
    Assign a new dict to `sample_sets`, `names` or `colors`; changing one
    in place does not redraw.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(8).tree_sequence
        >>> plot = OnewayStatsPlot(
        ...     ts=ts,
        ...     sample_sets={"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]},
        ...     window_size=1,
        ... )
        >>> plot.data().shape
        (1, 2)
    """

    ts = param.ClassSelector(
        class_=tskit.TreeSequence,
        default=None,
        doc="The tree sequence to analyse.",
    )
    sample_sets = param.Dict(
        default={},
        doc=(
            "Sample set key mapped to the list of its sample node ids; "
            "one curve per key, in this order."
        ),
    )
    names = param.Dict(
        default={},
        doc=(
            "Sample set key mapped to its name, which labels the curve. "
            "A key without a name is labelled by the key itself."
        ),
    )
    colors = param.Dict(
        default={},
        doc=(
            "Mapping from sample set name to colour. Names without an "
            "entry get a colour from a default palette."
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
    statistic = param.Selector(
        objects=["Tajimas_D", "diversity"],
        default="diversity",
        doc="Statistic. Names correspond to tskit method names.",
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

    def __init__(self, **params):
        """Create the plot and draw it.

        Raises:
            ValueError: If `mode` is not available for the trees.
        """
        super().__init__(**params)
        self._layout = pn.Column(sizing_mode="stretch_width")
        requested = self.mode
        self._offer_modes()
        if requested not in self.param.mode.objects:
            raise ValueError(
                f"Mode {requested!r} is not available for these trees; "
                f"use one of {self.param.mode.objects}"
            )
        self._layout[:] = self._build()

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

    @param.depends(
        "ts",
        "sample_sets",
        "names",
        "colors",
        "mode",
        "statistic",
        "window_size",
        "mark_outliers",
        "outlier_tail",
        watch=True,
    )
    def _update(self) -> None:
        if self._fix_mode():
            return  # setting the mode has redrawn the plot
        self._layout[:] = self._build()

    @property
    def controls(self) -> pn.Param:
        """The widgets of the options: statistic, window size and so on."""
        return pn.Param(
            self,
            parameters=[
                "mode",
                "statistic",
                "window_size",
                "mark_outliers",
                "outlier_tail",
            ],
            show_name=False,
            margin=0,
            sizing_mode="stretch_width",
        )

    def data(self) -> pd.DataFrame:
        """Compute the statistic of each sample set in windows.

        Returns:
            One row per window, indexed by window start, and one column per
            sample set, named by `names` (with a number added to a name
            that another set has).

        Raises:
            ValueError: If there is no tree sequence or no sample set.
        """
        if self.ts is None or len(self.sample_sets) == 0:
            raise ValueError("A tree sequence and a sample set are needed")
        data = windowed_stat(
            self.ts,
            self.sample_sets,
            stat=self.statistic,
            windows=windows_from_size(self.ts, self.window_size),
            mode=self.mode,
        )
        data.columns = [label for label, _ in self._labels(data.columns)]
        return data

    def _labels(self, keys) -> list[tuple[str, str]]:
        """Return the label and the name of each sample set.

        The name is the name of the set, or the key as text if it has none.
        The label names the curve: it is the name, unless that is already
        taken (two sets with one name, or keys `1` and `"1"`), in which
        case a number is added, so that every set gets its own curve.
        """
        pairs: list[tuple[str, str]] = []
        taken: set[str] = set()
        for key in keys:
            name = self.names.get(key, str(key))
            label = name
            count = 1
            while label in taken:
                count += 1
                label = f"{name} ({count})"
            taken.add(label)
            pairs.append((label, name))
        return pairs

    def _label_colors(self) -> dict[str, str]:
        """Return the colour of each label: that of the name of the set."""
        pairs = self._labels(self.sample_sets)
        return {
            label: self.colors[name]
            for label, name in pairs
            if name in self.colors
        }

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        if self.ts is None or len(self.sample_sets) == 0:
            return [
                pn.pane.Markdown("**Give a sample set to see this plot.**")
            ]
        data = self.data()
        marked = None
        notes = []
        if self.mark_outliers:
            marked = outlier_windows(data, tail=self.outlier_tail / 100)
            notes.append(outlier_note(self.outlier_tail))
        plots = curves_and_boxplots(
            data, self._label_colors(), self.statistic, marked
        )
        caption = pn.pane.Markdown(ONEWAY_FIG_TEXT[self.statistic])
        return [plots, *notes, caption]

    def __panel__(self) -> pn.Column:
        """Return the layout that Panel displays for this plot."""
        return self._layout
