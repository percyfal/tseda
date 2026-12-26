"""Principal component analysis of the samples of sample sets."""

import numpy as np
import pandas as pd
import panel as pn
import param

from tseda.compute import sample_pca
from tseda.widgets import HasHeight, HasLegendPosition, HasTitle, Scatter

from ._base import RecolorsInPlace, SampleSetsPlot

NO_PLOT_TEXT = (
    "**Give sample sets with at least three samples to see this plot.**"
)
PCA_TEXT = (
    "**PCA** - Principal components of the genetic relatedness between the "
    "samples. Each point is a sample (a node of the tree sequence), "
    "coloured by sample set; samples that are close are genetically similar. "
    "The percentage on an axis is the share of the total variance that the "
    "component explains. The components are found with a randomised "
    "algorithm and a fixed seed, so the plot is reproducible."
)


def _label(component: int, explained: np.ndarray) -> str:
    """Return the label of a component, with the variance it explains.

    Examples:
        >>> _label(1, np.array([0.244, 0.1]))
        'PC1 (24.4%)'
        >>> _label(1, np.array([np.nan]))
        'PC1'
    """
    share = explained[component - 1]
    if not np.isfinite(share):
        return f"PC{component}"
    return f"PC{component} ({100 * share:.1f}%)"


class PCAPlot(
    RecolorsInPlace,
    HasHeight,
    HasLegendPosition,
    HasTitle,
    SampleSetsPlot,
):
    """Plot two principal components of the samples as a scatter plot.

    The points are the sample nodes of the sample sets, coloured by set.
    The sets must not overlap, and a set without nodes is left out. The
    plot is made once and updated: assign to a parameter (or use
    `param.update` for several at once) and it redraws, whether the
    parameter is changed in code or with the widgets of `controls`. Assign
    a new dict to `sample_sets`, `names` or `colors`; changing one in place
    does not redraw. New colours alone are given to the existing scatter
    plot and the components are not computed again.

    Attributes:
        scatter: The `Scatter` widget of the drawing, or None if nothing is
            drawn.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> plot = PCAPlot(ts=ts, sample_sets={"a": [0, 1], "b": [2, 3]})
        >>> plot.data().columns.tolist()
        ['PC1', 'PC2', 'PC3', 'set', 'node', 'individual']
    """

    _watched = (
        "colors",
        "centre",
        "num_components",
        "x_component",
        "y_component",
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

    def _setup(self) -> None:
        self.scatter: Scatter | None = None

    @property
    def controls(self) -> pn.Column:
        """The widgets of the options: centring and components."""
        return self._assemble(
            pn.Param(
                self,
                parameters=[
                    "centre",
                    "num_components",
                    "x_component",
                    "y_component",
                ],
                show_name=False,
                margin=0,
                sizing_mode="stretch_width",
            )
        )

    def _recolor(self) -> bool:
        if self.scatter is None:
            return False
        self.scatter.colors = self.colors
        return True

    def _pca(self) -> tuple[pd.DataFrame, np.ndarray]:
        """Compute the scores and the variance explained by the components."""
        sample_sets = self._populated()
        labels = self._labels(sample_sets)
        named = dict(zip(labels, sample_sets.values(), strict=True))
        scores, _, explained = sample_pca(
            self.ts,
            named,
            num_components=self.num_components,
            centre=self.centre,
        )
        scores["node"] = scores.index
        individuals = self.ts.nodes_individual[scores.index.to_numpy()]
        scores["individual"] = individuals
        return scores, explained

    def data(self) -> pd.DataFrame:
        """Compute the coordinates of the samples on the components.

        Returns:
            One row per sample, indexed by node id, in the order of the
            sample sets. The columns `PC1`, `PC2`, ... hold the coordinates,
            `set` the name of the sample set, `node` the node id and
            `individual` the id of the individual of the node (-1 if none).

        Raises:
            ValueError: If there is no tree sequence, fewer than two
                samples, a node in two sample sets, a node that is not a
                sample, or two sample sets with the same name.
        """
        if self.ts is None:
            raise ValueError("A tree sequence is needed")
        return self._pca()[0]

    def _has_samples(self) -> bool:
        sets = self._populated()
        self._labels(sets)  # refuse equal names, whatever is drawn
        return self.ts is not None and sum(map(len, sets.values())) >= 3

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        if not self._has_samples():
            self.scatter = None
            return [pn.pane.Markdown(NO_PLOT_TEXT)]
        scores, explained = self._pca()
        x_name, y_name = f"PC{self.x_component}", f"PC{self.y_component}"
        if x_name not in scores or y_name not in scores:
            self.scatter = None
            return [
                pn.pane.Markdown(
                    f"**Choose components up to {len(explained)}**, the "
                    "number that was computed."
                )
            ]
        self.scatter = Scatter(
            data=scores,
            x=x_name,
            y=y_name,
            xlabel=_label(self.x_component, explained),
            ylabel=_label(self.y_component, explained),
            group="set",
            grouplabel="Sample set",
            hover=["node", "individual"],
            colors=self.colors,
            height=self.height,
            title=self.title,
            legend_position=self.legend_position,
        )
        shares = ", ".join(
            _label(number, explained)
            for number in range(1, len(explained) + 1)
        )
        return [
            self.scatter,
            pn.pane.Markdown(
                f"{PCA_TEXT}\n\nVariance explained: {shares}.",
                sizing_mode="stretch_width",
            ),
        ]
