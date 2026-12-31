"""Tests for the accessible genome in the statistics plots."""

import numpy as np
import pandas as pd
import panel as pn
import pytest
import tskit

import tseda.compute.stats as compute_stats
import tseda.plots._accessible as accessible_module
from tseda.compute import (
    read_accessible,
    windowed_pairwise_stat,
    windowed_stat,
)
from tseda.plots import BalancePlot, MultiwayStatsPlot, OnewayStatsPlot

SETS = {"a": [0, 1], "b": [2, 3]}

MASK = pd.DataFrame({"start": [0, 8], "end": [5, 10]})


def cherries():
    """Four samples, one tree ((0,1),(2,3)) on [0, 10), three sites.

    Sites at 1 (a mutation on sample 0), 6 (on sample 2) and 8 (on sample
    3). In windows of 5, set a has diversity 1 / 5 in the first window and
    set b has 2 / 5 in the second; the divergence is 0.5 for each site, so
    0.1 and 0.2.
    """
    tables = tskit.TableCollection(10)
    for _ in range(4):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    for time in (1, 1, 3):
        tables.nodes.add_row(time=time)
    for parent, child in [(4, 0), (4, 1), (5, 2), (5, 3), (6, 4), (6, 5)]:
        tables.edges.add_row(0, 10, parent, child)
    for position, node in [(1, 0), (6, 2), (8, 3)]:
        site = tables.sites.add_row(position, "0")
        tables.mutations.add_row(site, node=node, derived_state="1")
    tables.sort()
    return tables.tree_sequence()


def two_trees():
    """Four samples; ((0,1),(2,3)) on [0, 5) and (((0,1),2),3) on [5, 10).

    By hand, Sackin is 8 in the first tree and 9 in the second.
    """
    tables = tskit.TableCollection(10)
    for _ in range(4):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    for time in (1, 1, 3, 2, 3):
        tables.nodes.add_row(time=time)
    for parent, child, left, right in [
        (4, 0, 0, 10),
        (4, 1, 0, 10),
        (5, 2, 0, 5),
        (5, 3, 0, 5),
        (6, 4, 0, 5),
        (6, 5, 0, 5),
        (7, 4, 5, 10),
        (7, 2, 5, 10),
        (8, 7, 5, 10),
        (8, 3, 5, 10),
    ]:
        tables.edges.add_row(left, right, parent, child)
    tables.sort()
    return tables.tree_sequence()


def star_then_comb():
    """Four samples; a star on [0, 5) and ((0,1),2),3) on [5, 10).

    Colless is not defined for the star, so it is defined on half of the
    sequence, and on 5 of the 7 base pairs from 3 on.
    """
    tables = tskit.TableCollection(10)
    for _ in range(4):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    for time in (1, 1, 2, 3):
        tables.nodes.add_row(time=time)
    # 4 = star root (0-3) on [0, 5); 5 = (0, 1), 6 = (5, 2), 7 = (6, 3).
    for child in range(4):
        tables.edges.add_row(0, 5, 4, child)
    for parent, child in [(5, 0), (5, 1), (6, 5), (6, 2), (7, 6), (7, 3)]:
        tables.edges.add_row(5, 10, parent, child)
    tables.sort()
    return tables.tree_sequence()


def oneway(**params):
    return OnewayStatsPlot(
        ts=cherries(), sample_sets=SETS, window_size=5, **params
    )


def multiway(**params):
    plot = MultiwayStatsPlot(
        ts=cherries(), sample_sets=SETS, window_size=5, **params
    )
    plot.comparisons.value = [("a", "b")]
    plot.statistic = "divergence"
    return plot


def balance(**params):
    return BalancePlot(
        ts=two_trees(),
        sample_sets={"all": [0, 1, 2, 3]},
        window_size=5,
        **params,
    )


def texts_of(plot):
    return " ".join(
        pane.object
        for pane in plot.__panel__()
        if isinstance(pane, pn.pane.Markdown)
    )


def curve(plot, name):
    overlay = plot.__panel__()[0][0].object
    layer = next(layer for layer in overlay if layer.label == name)
    return layer.dimension_values(1).tolist()


@pytest.fixture
def mask_calls(monkeypatch):
    """Count the calls of `mask_inaccessible` made by the plots."""
    calls = []
    original = accessible_module.mask_inaccessible

    def counting(ts, accessible):
        calls.append(1)
        return original(ts, accessible)

    # The plot and the compute step must not both mask.
    monkeypatch.setattr(accessible_module, "mask_inaccessible", counting)
    monkeypatch.setattr(compute_stats, "mask_inaccessible", counting)
    return calls


# The statistic is per accessible base pair.


def test_diversity_is_per_accessible_base_pair():
    plot = oneway(accessible=MASK)
    # The second window has 2 accessible base pairs and the site at 8; the
    # site at 6 is not accessible.
    assert plot.data()["a"].tolist() == pytest.approx([0.2, 0])
    assert plot.data()["b"].tolist() == pytest.approx([0, 0.5])
    assert curve(plot, "b") == pytest.approx([0, 0.5])


def test_without_a_mask_all_of_the_sequence_counts():
    assert oneway().data()["b"].tolist() == pytest.approx([0, 0.4])


def test_the_data_is_that_of_the_compute_step():
    plot = oneway(accessible=MASK)
    expected = windowed_stat(
        cherries(), SETS, windows=[0, 5, 10], accessible=MASK
    )
    np.testing.assert_allclose(plot.data().to_numpy(), expected.to_numpy())


def test_a_window_without_accessible_sequence_has_no_value():
    plot = oneway(accessible=pd.DataFrame({"start": [0], "end": [5]}))
    assert plot.data()["b"].isna().tolist() == [False, True]


def test_the_multiway_plot_divides_the_divergence_too():
    plot = multiway(accessible=MASK)
    expected = windowed_pairwise_stat(
        cherries(),
        SETS,
        [("a", "b")],
        stat="divergence",
        windows=[0, 5, 10],
        accessible=MASK,
    )
    assert plot.data()["a-b"].tolist() == pytest.approx([0.1, 0.25])
    np.testing.assert_allclose(plot.data().to_numpy(), expected.to_numpy())


def test_a_ratio_is_not_divided_by_the_length():
    plot = multiway(accessible=MASK)
    plot.statistic = "Fst"
    expected = windowed_pairwise_stat(
        cherries(),
        SETS,
        [("a", "b")],
        stat="Fst",
        windows=[0, 5, 10],
        accessible=MASK,
    )
    np.testing.assert_allclose(plot.data().to_numpy(), expected.to_numpy())
    assert (plot.data()["a-b"].dropna() <= 1).all()


# Changing the mask.


def test_a_new_mask_redraws_and_none_goes_back():
    plot = oneway(accessible=MASK)
    plot.accessible = pd.DataFrame({"start": [0], "end": [10]})
    assert curve(plot, "b") == pytest.approx([0, 0.4])
    plot.accessible = MASK
    assert curve(plot, "b") == pytest.approx([0, 0.5])
    plot.accessible = None
    assert curve(plot, "b") == pytest.approx([0, 0.4])


def test_the_mask_and_other_options_redraw_once():
    plot = oneway()
    builds = []
    original = plot._build

    def counting():
        builds.append(1)
        return original()

    plot._build = counting
    plot.param.update(accessible=MASK, window_size=10)
    assert len(builds) == 1


def test_the_tree_sequence_is_masked_once_for_the_same_mask(mask_calls):
    plot = oneway(accessible=MASK)
    plot.window_size = 10
    plot.statistic = "Tajimas_D"
    plot.colors = {"a": "red"}
    assert len(mask_calls) == 1
    plot.accessible = MASK.copy()  # the same intervals
    assert len(mask_calls) == 1
    plot.accessible = MASK.iloc[:1]
    assert len(mask_calls) == 2


def test_a_new_tree_sequence_is_masked_again(mask_calls):
    plot = oneway(accessible=MASK)
    plot.ts = cherries()
    assert len(mask_calls) == 2


def test_the_mask_is_not_a_control():
    plot = oneway(accessible=MASK)
    shown = [w.name for w in plot.controls.select(pn.widgets.Widget)]
    assert "Accessible" not in shown


# Intervals that cannot be used.


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (pd.DataFrame({"start": [5], "end": [11]}), "outside the sequence"),
        (pd.DataFrame({"start": [5], "end": [5]}), "end after"),
        (pd.DataFrame({"start": [], "end": []}), "no accessible interval"),
        (pd.DataFrame({"start": [1]}), "need"),
    ],
)
def test_intervals_that_cannot_be_used_are_refused(table, message):
    plot = oneway()
    with pytest.raises(ValueError, match=message):
        plot.accessible = table
    with pytest.raises(ValueError, match=message):
        plot.data()


# What the caption says.


def test_the_caption_says_what_is_left_out_and_how_much_is_left():
    text = texts_of(oneway(accessible=MASK))
    assert "Only the accessible part" in text
    assert "per accessible base pair" in text
    # 7 of 10 base pairs and 2 of the 3 sites.
    assert "70% of the sequence (7 of 10 base pairs)" in text
    assert "2 of 3 sites" in text


def test_a_ratio_is_not_said_to_be_per_base_pair():
    plot = oneway(accessible=MASK)
    plot.statistic = "Tajimas_D"
    text = texts_of(plot)
    assert "Only the accessible part" in text
    assert "per accessible base pair" not in text


def test_there_is_no_note_without_a_mask():
    assert "accessible" not in texts_of(oneway())


def test_the_caption_keeps_the_note_on_z_scores():
    plot = oneway(accessible=MASK, z_transform=True)
    text = texts_of(plot)
    assert "Only the accessible part" in text
    assert "Z scores" in text


def test_a_tree_sequence_without_sites_has_no_count_of_sites():
    ts = tskit.Tree.generate_balanced(4, span=10).tree_sequence
    plot = OnewayStatsPlot(ts=ts, sample_sets=SETS, window_size=5)
    plot.accessible = MASK
    assert "base pairs) is accessible." in texts_of(plot)


# The counts per window.


def test_the_counts_per_window_follow_the_windows_of_the_plot():
    table = oneway(accessible=MASK).accessibility()
    assert table.index.tolist() == [0, 5]
    assert table["accessible_length"].tolist() == [5, 2]
    assert table["accessible_sites"].tolist() == [1, 1]
    assert table["sites"].tolist() == [1, 2]


def test_there_are_no_counts_without_a_mask_or_a_tree_sequence():
    assert oneway().accessibility() is None
    assert OnewayStatsPlot().accessibility() is None


# The balance plot.


def test_the_balance_of_a_tree_counts_for_its_accessible_part():
    # Sackin is 8 on [0, 5) and 9 on [5, 10); 1 and 2 of it are accessible.
    plot = balance(accessible=pd.DataFrame({"start": [4], "end": [7]}))
    assert plot.data()["all"].tolist() == [8, 9]
    plot.window_size = 10
    assert plot.data()["all"].tolist() == pytest.approx([26 / 3])
    assert curve(plot, "all") == pytest.approx([26 / 3])


def test_a_balance_window_without_accessible_trees_has_no_value():
    plot = balance(accessible=pd.DataFrame({"start": [0], "end": [5]}))
    assert plot.data()["all"].isna().tolist() == [False, True]


def test_the_balance_mask_does_not_compute_the_trees_again(monkeypatch):
    calls = []
    original = tskit.TreeSequence.simplify

    def counting(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    plot = balance()
    monkeypatch.setattr(tskit.TreeSequence, "simplify", counting)
    plot.accessible = MASK
    plot.accessible = MASK.iloc[:1]
    assert calls == []


def test_the_balance_caption_counts_the_accessible_sequence():
    plot = balance(accessible=MASK)
    plot.statistic = "colless"
    text = texts_of(plot)
    assert "Share of the accessible sequence where the index" in text
    assert "Only the accessible part" in text
    assert "per accessible base pair" not in text
    assert "Share of the sequence" in texts_of(balance())


def test_the_defined_share_is_of_the_accessible_sequence():
    plot = BalancePlot(
        ts=star_then_comb(), sample_sets={"all": range(4)}, window_size=5
    )
    plot.statistic = "colless"
    assert "all 50%" in texts_of(plot)
    plot.accessible = pd.DataFrame({"start": [3], "end": [10]})
    assert "all 71%" in texts_of(plot)


def test_the_multiway_plot_masks_once_too(mask_calls):
    plot = multiway(accessible=MASK)
    plot.window_size = 10
    plot.statistic = "Fst"
    assert len(mask_calls) == 1


@pytest.mark.parametrize("kind", [oneway, multiway, balance])
def test_the_intervals_of_a_bed_file_go_to_the_plots(kind, tmp_path):
    path = tmp_path / "callable.bed"
    path.write_text("chr1\t8\t10\nchr1\t0\t5\nchr2\t0\t10\n")
    from_file = kind(accessible=read_accessible(path, "chr1"))
    expected = kind(accessible=MASK)
    pd.testing.assert_frame_equal(from_file.data(), expected.data())
    assert from_file.accessibility().equals(expected.accessibility())
