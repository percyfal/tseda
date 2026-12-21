"""Tests for the x range that statistics plots can share."""

import holoviews as hv
import pandas as pd
import panel as pn
import pytest
from bokeh.models import Range1d

from tseda.plots import MultiwayStatsPlot, OnewayStatsPlot
from tseda.vpages.stats import StatsPage

GENES = pd.DataFrame({"start": [10, 60], "end": [50, 90]})


def make(kind, ts, **options):
    plot = kind(
        ts=ts,
        sample_sets={"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]},
        window_size=50,
        **options,
    )
    if kind is MultiwayStatsPlot:
        plot.comparisons.value = [("a", "b")]
    return plot


def curves_figure(plot):
    """Return the Bokeh figure of the curves of a plot."""
    first = plot.__panel__()[0]
    # With a gene track the first item is a column: the track, then the row.
    row = first if isinstance(first, pn.Row) else first[1]
    return hv.render(row[0].object)


@pytest.fixture(params=[OnewayStatsPlot, MultiwayStatsPlot])
def kind(request):
    return request.param


@pytest.mark.parametrize("annotations", [None, GENES])
def test_plots_given_one_x_range_share_it(kind, small_ts, annotations):
    shared = Range1d(start=0, end=100)
    first = make(kind, small_ts, x_range=shared, annotations=annotations)
    second = make(
        OnewayStatsPlot, small_ts, x_range=shared, annotations=annotations
    )
    assert curves_figure(first).x_range is shared
    assert curves_figure(second).x_range is shared


def test_the_gene_track_uses_the_given_x_range(kind, small_ts):
    shared = Range1d(start=0, end=100)
    plot = make(kind, small_ts, x_range=shared, annotations=GENES)
    track = plot.__panel__()[0][0][1].object
    assert track.x_range is shared


def test_plots_have_their_own_x_range_by_default(small_ts):
    first = make(OnewayStatsPlot, small_ts, annotations=GENES)
    second = make(OnewayStatsPlot, small_ts, annotations=GENES)
    assert curves_figure(first).x_range is not curves_figure(second).x_range


def test_a_new_x_range_redraws_the_plot(kind, small_ts):
    plot = make(kind, small_ts)
    shared = Range1d(start=0, end=100)
    plot.x_range = shared
    assert curves_figure(plot).x_range is shared


def test_the_statistics_page_links_the_x_axes_of_its_plots(ds):
    page = StatsPage(datastore=ds)
    oneway, multiway = page.oneway.plot, page.multiway.plot
    assert oneway.x_range is multiway.x_range
    assert oneway.x_range.start == 0
    assert oneway.x_range.end == ds.tsm.ts.sequence_length
    # Showing the pages gives the plots the selected sample sets.
    page.oneway.__panel__()
    page.multiway.__panel__()
    multiway.comparisons.value = list(multiway.comparisons.options.values())[
        :1
    ]
    assert curves_figure(oneway).x_range is curves_figure(multiway).x_range
