"""Population structure: heatmaps of GNN and Fst between sample sets.

Todo:
- a dendrogram and Z-score normalisation of the GNN cluster plot
"""

import pandas as pd
import panel as pn
import param

from tseda.compute import fst_matrix, gnn_mean
from tseda.widgets import Heatmap

from ._base import SampleSetsPlot

NO_PLOT_TEXT = "**Give at least two sample sets to see this plot.**"

GNN_CLUSTER_TEXT = (
    "**GNN cluster plot** - This heatmap visualizes the genealogical "
    "relationships between individuals based on the proportions of their "
    "genealogical nearest neighbors (GNN)."
)

FST_TEXT = (
    "**Fst Plot** - Shows the fixation index (Fst) between different sample "
    "sets, allowing comparison of genetic diversity across populations."
)


class _MatrixPlot(SampleSetsPlot):
    """A heatmap of a value between every two sample sets, with a caption.

    A subclass makes the table in `_matrix` and gives the `caption`.

    Attributes:
        heatmap: The `Heatmap` widget of the drawing, or None if nothing is
            drawn (fewer than two sample sets).
    """

    caption = ""

    height = param.Integer(
        default=300,
        bounds=(50, None),
        doc="Height in pixels of the heatmap.",
    )
    title = param.String(default="", doc="Title of the heatmap.")

    def _setup(self) -> None:
        self.heatmap: Heatmap | None = None
        # The matrix does not depend on the height: resize the drawn heatmap
        # instead of computing the matrix again.
        self.param.watch(self._restyle, ["height", "title"])

    def _restyle(self, *events) -> None:
        """Give the heatmap the new height or title, if there is one."""
        if self.heatmap is not None:
            self.heatmap.param.update(
                **{event.name: event.new for event in events}
            )

    def _matrix(self, sample_sets: dict, labels: list[str]) -> pd.DataFrame:
        """Return the table to plot, labelled by `labels`."""
        raise NotImplementedError

    def data(self) -> pd.DataFrame:
        """Compute the table that the heatmap shows.

        Returns:
            One row and one column per sample set, labelled by the names of
            the sets.

        Raises:
            ValueError: If there is no tree sequence, fewer than two sample
                sets have nodes, or two sample sets have the same name.
        """
        sample_sets = self._populated()
        labels = self._labels(sample_sets)
        if self.ts is None or len(sample_sets) < 2:
            raise ValueError("A tree sequence and two sample sets are needed")
        return self._matrix(sample_sets, labels)

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        sample_sets = self._populated()
        self._labels(sample_sets)  # refuse equal names, whatever is drawn
        if self.ts is None or len(sample_sets) < 2:
            self.heatmap = None
            return [pn.pane.Markdown(NO_PLOT_TEXT)]
        self.heatmap = Heatmap(
            data=self.data(), height=self.height, title=self.title
        )
        return [
            self.heatmap,
            pn.pane.Markdown(self.caption, sizing_mode="stretch_width"),
        ]


class GNNClusterPlot(_MatrixPlot):
    """Plot the mean GNN between sample sets as a heatmap.

    Each row is a focal sample set and each column a reference set. A cell
    is the mean, over the samples of the focal set, of the proportion of
    their genealogical nearest neighbours that are in the reference set.
    Rows are ordered by name; columns follow `sample_sets`. The sample sets
    must not overlap, and a set without nodes is left out. The plot is made
    once and updated: assign to a parameter (or use `param.update` for
    several at once) and it redraws. Assign a new dict to `sample_sets` or
    `names`; changing one in place does not redraw.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> plot = GNNClusterPlot(
        ...     ts=ts, sample_sets={"a": [0, 1], "b": [2, 3]}
        ... )
        >>> plot.data().to_numpy().tolist()
        [[1.0, 0.0], [0.0, 1.0]]
    """

    caption = GNN_CLUSTER_TEXT

    def _matrix(self, sample_sets: dict, labels: list[str]) -> pd.DataFrame:
        data = gnn_mean(self.ts, sample_sets)
        data.index = labels
        data.columns = labels
        return data.sort_index()


class FstPlot(_MatrixPlot):
    """Plot Fst between every two sample sets as a heatmap.

    The plot is updated as described for `GNNClusterPlot`. A set without
    nodes is left out.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> plot = FstPlot(ts=ts, sample_sets={"a": [0, 1], "b": [2, 3]})
        >>> plot.data().shape
        (2, 2)
    """

    caption = FST_TEXT

    def _matrix(self, sample_sets: dict, labels: list[str]) -> pd.DataFrame:
        data = fst_matrix(self.ts, sample_sets)
        data.index = labels
        data.columns = labels
        return data
