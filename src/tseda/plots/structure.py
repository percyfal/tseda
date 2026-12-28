"""Population structure: heatmaps of GNN and Fst between sample sets."""

import pandas as pd
import panel as pn
import param

from tseda.compute import cluster_matrix, fst_matrix, gnn_mean, zscore
from tseda.widgets import HasHeight, HasTitle, Heatmap

from ._base import SampleSetsPlot

NO_PLOT_TEXT = "**Give at least two sample sets to see this plot.**"

GNN_CLUSTER_TEXT = (
    "**GNN cluster plot** - This heatmap visualizes the genealogical "
    "relationships between individuals based on the proportions of their "
    "genealogical nearest neighbors (GNN)."
)
GNN_CLUSTER_ORDER_TEXT = (
    " The sample sets are ordered by hierarchical clustering (average "
    "linkage of the euclidean distances between the rows), shown as the "
    "dendrogram on the left."
)
GNN_ZSCORE_TEXT = (
    " Each column is a Z-score of its own values, as in Fig. 4 of "
    "Kelleher et al. (2019)."
)
GNN_ZSCORE_CLUSTER_TEXT = (
    " The rows are clustered on the Z-scores, as in that figure."
)

FST_TEXT = (
    "**Fst Plot** - Shows the fixation index (Fst) between different sample "
    "sets, allowing comparison of genetic diversity across populations."
)
FST_ORDER_TEXT = (
    " The sample sets are ordered by hierarchical clustering (average "
    "linkage) of the Fst values between them, shown as the dendrogram on "
    "the left."
)


class _MatrixPlot(HasHeight, HasTitle, SampleSetsPlot):
    """A heatmap of a value between every two sample sets, with a caption.

    A subclass makes the square table in `_matrix`, in the order of the
    sample sets, and gives the `caption`. With `cluster` the rows and the
    columns are put in the order of the hierarchical clustering of the
    rows, and a dendrogram is drawn beside them.

    Attributes:
        heatmap: The `Heatmap` widget of the drawing, or None if nothing is
            drawn (fewer than two sample sets).
    """

    _watched = ("cluster",)
    # The parameters that `controls` shows.
    _control_names = ("cluster",)

    caption = ""
    #: Text added to the caption when the sample sets are clustered.
    order_text = ""
    #: Whether the table holds distances between the sets (Fst), not
    #: values to be compared by their euclidean distance.
    distances = False

    height = param.Integer(
        default=300,
        doc=(
            "Height in pixels of the heatmap; of the squares, that is, when "
            "there is a dendrogram."
        ),
    )
    title = param.String(doc="Title of the heatmap.")
    cluster = param.Boolean(
        default=True,
        doc=(
            "Order the sample sets by hierarchical clustering and draw a "
            "dendrogram. Otherwise they are in the order that the subclass "
            "gives."
        ),
    )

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

    @property
    def controls(self) -> pn.viewable.Viewable:
        """The widgets of the options of the plot."""
        options = pn.Param(
            self,
            parameters=list(self._control_names),
            show_name=False,
            margin=0,
            sizing_mode="stretch_width",
        )
        return self._assemble(options)

    def _matrix(self, sample_sets: dict, labels: list[str]) -> pd.DataFrame:
        """Return the square table to plot, labelled by `labels`."""
        raise NotImplementedError

    def _unclustered(self, table: pd.DataFrame) -> pd.DataFrame:
        """Return the table in the order it has without the clustering."""
        return table

    def _drawn(self) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Compute the table to draw, and the segments of its dendrogram."""
        sample_sets = self._populated()
        labels = self._labels(sample_sets)
        if self.ts is None or len(sample_sets) < 2:
            raise ValueError("A tree sequence and two sample sets are needed")
        table = self._matrix(sample_sets, labels)
        if not self.cluster:
            return self._unclustered(table), None
        result = cluster_matrix(table, precomputed=self.distances)
        return table.iloc[result.order, result.order], result.segments

    def data(self) -> pd.DataFrame:
        """Compute the table that the heatmap shows.

        Returns:
            One row and one column per sample set, labelled by the names of
            the sets, in the order of the clustering if `cluster` is set.

        Raises:
            ValueError: If there is no tree sequence, fewer than two sample
                sets have nodes, or two sample sets have the same name.
        """
        return self._drawn()[0]

    def _clabel(self) -> str:
        """Return the title of the colour bar."""
        return ""

    def _build(self) -> list:
        """Make the contents of the plot from the current parameters."""
        sample_sets = self._populated()
        self._labels(sample_sets)  # refuse equal names, whatever is drawn
        if self.ts is None or len(sample_sets) < 2:
            self.heatmap = None
            return [pn.pane.Markdown(NO_PLOT_TEXT)]
        table, segments = self._drawn()
        self.heatmap = Heatmap(
            data=table,
            dendrogram=segments,
            clabel=self._clabel(),
            height=self.height,
            title=self.title,
        )
        return [
            self.heatmap,
            pn.pane.Markdown(self._caption(), sizing_mode="stretch_width"),
        ]

    def _caption(self) -> str:
        """Return the caption, with what the options add."""
        return self.caption + (self.order_text if self.cluster else "")


class GNNClusterPlot(_MatrixPlot):
    """Plot the mean GNN between sample sets as a heatmap.

    Each row is a focal sample set and each column a reference set. A cell
    is the mean, over the samples of the focal set, of the proportion of
    their genealogical nearest neighbours that are in the reference set.
    The sets are ordered by the hierarchical clustering of the rows (average
    linkage of their euclidean distances), with a dendrogram; with
    `cluster=False` the rows are ordered by name and the columns follow
    `sample_sets`. With `zscore` each column is first expressed as a Z score
    of its own values, and the rows are clustered on the Z scores, as in
    Fig. 4 of Kelleher et al. (2019), which clusters individuals; here each
    row is a sample set. The paper does not say which linkage and distance it
    used; this plot uses average linkage and euclidean distances. The sample
    sets must not overlap, and a set without nodes is left out. The plot is
    made once and updated: assign to a parameter (or use `param.update` for
    several at once) and it redraws. Assign a new dict to `sample_sets` or
    `names`; changing one in place does not redraw.

    References:
        Kelleher J, Wong Y, Wohns AW, Fadil C, Albers PK, McVean G (2019).
        Inferring whole-genome histories in large population datasets.
        Nature Genetics 51(9):1330-1338. doi:10.1038/s41588-019-0483-y

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> plot = GNNClusterPlot(
        ...     ts=ts, sample_sets={"a": [0, 1], "b": [2, 3]}
        ... )
        >>> plot.data().to_numpy().tolist()
        [[1.0, 0.0], [0.0, 1.0]]
    """

    _watched = ("zscore",)
    _control_names = ("cluster", "zscore")

    caption = GNN_CLUSTER_TEXT
    order_text = GNN_CLUSTER_ORDER_TEXT

    zscore = param.Boolean(
        default=False,
        doc=(
            "Express each column as a Z score of its own values before "
            "the rows are clustered and drawn."
        ),
    )

    def _matrix(self, sample_sets: dict, labels: list[str]) -> pd.DataFrame:
        data = gnn_mean(self.ts, sample_sets)
        data.index = labels
        data.columns = labels
        return zscore(data) if self.zscore else data

    def _unclustered(self, table: pd.DataFrame) -> pd.DataFrame:
        return table.sort_index()

    def _clabel(self) -> str:
        return "Z-score" if self.zscore else ""

    def _caption(self) -> str:
        text = super()._caption()
        if not self.zscore:
            return text
        text += GNN_ZSCORE_TEXT
        return text + (GNN_ZSCORE_CLUSTER_TEXT if self.cluster else "")


class FstPlot(_MatrixPlot):
    """Plot Fst between every two sample sets as a heatmap.

    With `cluster` the sample sets are ordered by the hierarchical
    clustering (average linkage) of the Fst values between them, with a
    dendrogram; with `cluster=False` they follow `sample_sets`. The plot is
    updated as described for `GNNClusterPlot`. A set without nodes is left
    out.

    Examples:
        >>> import tskit
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> plot = FstPlot(ts=ts, sample_sets={"a": [0, 1], "b": [2, 3]})
        >>> plot.data().shape
        (2, 2)
    """

    caption = FST_TEXT
    order_text = FST_ORDER_TEXT
    distances = True

    def _matrix(self, sample_sets: dict, labels: list[str]) -> pd.DataFrame:
        data = fst_matrix(self.ts, sample_sets)
        data.index = labels
        data.columns = labels
        return data
