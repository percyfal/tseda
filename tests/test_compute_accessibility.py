"""Tests for masking the inaccessible part of a genome."""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tskit
import tszip

import tseda.compute.stats as stats_module
from tseda.compute import (
    accessibility_summary,
    accessible_lengths,
    check_accessible,
    inaccessible_intervals,
    mask_inaccessible,
    read_accessible,
    windowed_pairwise_stat,
    windowed_stat,
)

DATED = Path(__file__).parent / "data" / "test.trees.tsdate.tseda"

SETS = {"a": [0, 1], "b": [2, 3]}


def cherries():
    """Four samples, one tree ((0,1),(2,3)) on [0, 10), three sites.

    Sites at 1 (a mutation on sample 0), 6 (on sample 2) and 8 (on sample
    3). In site mode the diversity of a set of two samples is 1 for a site
    where they differ, and the divergence between a and b is 0.5 for each
    of these sites, since two of the four pairs differ.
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

    The mean branch distance between a and b is 6 in the first tree (they
    join at time 3) and 5 in the second.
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


MASK = [(0, 5), (8, 10)]


@pytest.fixture(scope="module")
def dated():
    """The test data, with calibrated times so that branch mode works."""
    return tszip.load(DATED)


# The accessible intervals


def test_intervals_are_sorted_and_merged():
    ts = cherries()
    merged = check_accessible(ts, [(8, 10), (0, 2), (2, 3), (1, 4)])
    assert merged.tolist() == [[0, 4], [8, 10]]


def test_intervals_that_touch_are_joined():
    assert check_accessible(cherries(), [(2, 3), (0, 2)]).tolist() == [[0, 3]]


def test_an_interval_inside_another_is_absorbed():
    assert check_accessible(cherries(), [(0, 9), (2, 3)]).tolist() == [[0, 9]]


def test_a_table_with_start_and_end_is_accepted():
    table = pd.DataFrame({"start": [6, 0], "end": [7, 2], "name": ["x", "y"]})
    assert check_accessible(cherries(), table).tolist() == [[0, 2], [6, 7]]


@pytest.mark.parametrize(
    ("intervals", "message"),
    [
        ([], "no accessible interval"),
        ([(1, 2, 3)], "pairs"),
        ([(0, np.nan)], "finite"),
        ([(0, np.inf)], "finite"),
        ([(3, 3)], "end after"),
        ([(4, 3)], "end after"),
        ([(-1, 3)], "outside the sequence"),
        ([(0, 11)], "outside the sequence"),
    ],
)
def test_invalid_intervals_are_refused(intervals, message):
    with pytest.raises(ValueError, match=message):
        check_accessible(cherries(), intervals)


def test_a_table_without_the_columns_is_refused():
    with pytest.raises(ValueError, match="start"):
        check_accessible(cherries(), pd.DataFrame({"end": [3]}))


def test_the_inaccessible_intervals_are_the_gaps():
    ts = cherries()
    assert inaccessible_intervals(ts, MASK).tolist() == [[5, 8]]
    assert inaccessible_intervals(ts, [(2, 4)]).tolist() == [[0, 2], [4, 10]]
    assert len(inaccessible_intervals(ts, [(0, 10)])) == 0


def test_masking_removes_the_edges_and_the_sites_of_the_gaps():
    ts = two_trees()
    masked = mask_inaccessible(ts, [(0, 3)])
    assert masked.sequence_length == 10
    assert masked.first().num_edges == ts.first().num_edges
    assert masked.at(6).num_edges == 0
    sites = mask_inaccessible(cherries(), MASK)
    assert sites.sites_position.tolist() == [1, 8]


def test_a_tree_sequence_that_is_all_accessible_is_returned_as_it_is():
    ts = cherries()
    assert mask_inaccessible(ts, [(0, 10)]) is ts


def test_the_accessible_length_of_windows():
    # 10 + 10 base pairs in [0, 10) and [30, 40).
    lengths = accessible_lengths([(0, 10), (30, 40)], [0, 5, 20, 35, 50])
    assert lengths.tolist() == [5, 5, 5, 5]


def test_a_window_inside_a_gap_or_beyond_the_intervals_has_no_length():
    lengths = accessible_lengths([(10, 20), (30, 40)], [0, 5, 25, 28, 50])
    assert lengths.tolist() == [0, 10, 0, 10]


def test_the_lengths_of_the_windows_add_up_to_the_accessible_length():
    breakpoints = np.linspace(0, 100, 13)
    lengths = accessible_lengths([(3, 17), (40, 41), (60, 99)], breakpoints)
    assert lengths.sum() == pytest.approx(14 + 1 + 39)


def test_the_lengths_ignore_other_columns_of_a_table():
    table = pd.DataFrame(
        {"name": ["x", "y"], "end": [10, 40], "start": [0, 30]}
    )
    lengths = accessible_lengths(table, [0, 5, 20, 35, 50])
    assert lengths.tolist() == [5, 5, 5, 5]


# Reading a BED file


def test_a_bed_file_is_read(tmp_path):
    path = tmp_path / "callable.bed"
    path.write_text("chr1\t20\t30\nchr1\t0\t10\nchr2\t5\t6\n")
    assert read_accessible(path, "chr1").values.tolist() == [[0, 10], [20, 30]]
    assert read_accessible(path, "chr2").values.tolist() == [[5, 6]]


def test_the_bed_intervals_are_a_table_of_start_and_end(tmp_path):
    path = tmp_path / "callable.bed"
    path.write_text("chr1\t20\t30\nchr1\t0\t10\n")
    table = read_accessible(path, "chr1")
    assert isinstance(table, pd.DataFrame)
    assert table.columns.tolist() == ["start", "end"]
    assert table.index.tolist() == [0, 1]


def test_a_compressed_bed_file_is_read(tmp_path):
    path = tmp_path / "callable.bed.gz"
    with gzip.open(path, "wt") as handle:
        handle.write("chr1\t0\t10\n")
    assert read_accessible(path, "chr1").values.tolist() == [[0, 10]]


def test_a_file_that_is_not_bed_is_refused(tmp_path):
    path = tmp_path / "genes.gff3"
    path.write_text("chr1\t.\tgene\t1\t10\t.\t+\t.\tID=a\n")
    with pytest.raises(ValueError, match="not a BED file"):
        read_accessible(path, "chr1")


def test_a_sequence_that_is_not_in_the_file_is_refused(tmp_path):
    path = tmp_path / "callable.bed"
    path.write_text("chr1\t0\t10\n")
    with pytest.raises(ValueError, match="chr9"):
        read_accessible(path, "chr9")


# Statistics of the accessible part


def test_the_diversity_is_per_accessible_base_pair():
    ts = cherries()
    unmasked = windowed_stat(ts, SETS, windows=[0, 5, 10])
    assert unmasked["a"].tolist() == pytest.approx([1 / 5, 0])
    assert unmasked["b"].tolist() == pytest.approx([0, 2 / 5])
    masked = windowed_stat(ts, SETS, windows=[0, 5, 10], accessible=MASK)
    # The site at 6 is not accessible, so only the one at 8 counts, in the
    # 2 accessible base pairs of [5, 10).
    assert masked["a"].tolist() == pytest.approx([1 / 5, 0])
    assert masked["b"].tolist() == pytest.approx([0, 1 / 2])


def test_the_divergence_is_per_accessible_base_pair():
    ts = cherries()
    pairs = [("a", "b")]
    unmasked = windowed_pairwise_stat(
        ts, SETS, pairs, stat="divergence", windows=[0, 5, 10]
    )
    assert unmasked[("a", "b")].tolist() == pytest.approx([0.5 / 5, 1 / 5])
    masked = windowed_pairwise_stat(
        ts,
        SETS,
        pairs,
        stat="divergence",
        windows=[0, 5, 10],
        accessible=MASK,
    )
    assert masked[("a", "b")].tolist() == pytest.approx([0.5 / 5, 0.5 / 2])


def test_the_branch_diversity_follows_the_trees_of_the_accessible_part():
    ts = two_trees()
    pairs = [("a", "b")]
    kwargs = {"stat": "divergence", "windows": 1, "mode": "branch"}
    full = windowed_pairwise_stat(ts, SETS, pairs, **kwargs)
    assert full.iloc[0, 0] == pytest.approx((5 * 6 + 5 * 5) / 10)
    # [3, 8) holds 2 of the first tree (6) and 3 of the second (5).
    masked = windowed_pairwise_stat(
        ts, SETS, pairs, accessible=[(3, 8)], **kwargs
    )
    assert masked.iloc[0, 0] == pytest.approx((2 * 6 + 3 * 5) / 5)


@pytest.mark.parametrize("mode", ["site", "branch"])
@pytest.mark.parametrize(
    "stat", ["diversity", "Tajimas_D", "divergence", "Fst"]
)
def test_masked_values_equal_those_of_the_accessible_part_alone(
    dated, stat, mode
):
    """Mask [0.2 L, 0.5 L): window [0, 0.5 L) is the same as [0, 0.2 L)."""
    length = dated.sequence_length
    sets = {key: dated.samples(population=key).tolist() for key in (0, 1)}
    mask = [(0, 0.2 * length), (0.5 * length, length)]
    masked_windows = [0, 0.5 * length, length]
    direct_windows = [0, 0.2 * length, length]
    if stat in ("diversity", "Tajimas_D"):
        masked = windowed_stat(
            dated, sets, stat, masked_windows, mode, accessible=mask
        )
        direct = windowed_stat(dated, sets, stat, direct_windows, mode)
    else:
        pairs = [(0, 1)]
        masked = windowed_pairwise_stat(
            dated, sets, pairs, stat, masked_windows, mode, accessible=mask
        )
        direct = windowed_pairwise_stat(
            dated, sets, pairs, stat, direct_windows, mode
        )
    assert np.isfinite(direct.iloc[0].to_numpy()).all()
    assert masked.iloc[0].to_numpy() == pytest.approx(
        direct.iloc[0].to_numpy()
    )


@pytest.mark.parametrize("mode", ["site", "branch"])
@pytest.mark.parametrize(
    "stat", ["diversity", "Tajimas_D", "divergence", "Fst"]
)
def test_a_window_without_accessible_sequence_is_a_gap(dated, stat, mode):
    length = dated.sequence_length
    sets = {key: dated.samples(population=key).tolist() for key in (0, 1)}
    kwargs = {
        "windows": [0, 0.5 * length, length],
        "mode": mode,
        "accessible": [(0, 0.5 * length)],
    }
    if stat in ("diversity", "Tajimas_D"):
        table = windowed_stat(dated, sets, stat, **kwargs)
    else:
        table = windowed_pairwise_stat(dated, sets, [(0, 1)], stat, **kwargs)
    assert table.iloc[1].isna().all()
    assert table.iloc[0].notna().all()


def test_all_of_the_sequence_accessible_changes_nothing(dated):
    sets = {key: dated.samples(population=key).tolist() for key in (0, 1)}
    length = dated.sequence_length
    plain = windowed_stat(dated, sets, windows=4)
    whole = windowed_stat(dated, sets, windows=4, accessible=[(0, length)])
    pd.testing.assert_frame_equal(plain, whole)
    plain = windowed_pairwise_stat(dated, sets, [(0, 1)], windows=4)
    whole = windowed_pairwise_stat(
        dated, sets, [(0, 1)], windows=4, accessible=[(0, length)]
    )
    pd.testing.assert_frame_equal(plain, whole)


def test_a_tree_sequence_that_is_masked_already_is_not_masked_again(
    monkeypatch,
):
    ts = cherries()
    calls = []
    original = stats_module.mask_inaccessible

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(stats_module, "mask_inaccessible", counting)
    once = windowed_stat(ts, SETS, windows=2, accessible=MASK)
    assert len(calls) == 1
    done = mask_inaccessible(ts, MASK)
    again = windowed_stat(done, SETS, windows=2, accessible=MASK, masked=True)
    assert len(calls) == 1  # computed here, not in windowed_stat
    pd.testing.assert_frame_equal(once, again)


def test_invalid_intervals_are_refused_by_the_statistics():
    with pytest.raises(ValueError, match="outside the sequence"):
        windowed_stat(cherries(), SETS, accessible=[(0, 11)])
    with pytest.raises(ValueError, match="outside the sequence"):
        windowed_pairwise_stat(
            cherries(), SETS, [("a", "b")], accessible=[(0, 11)]
        )


# The summary of the accessible bases and sites


def test_the_summary_counts_bases_and_sites_in_windows():
    table = accessibility_summary(cherries(), MASK, windows=[0, 5, 10])
    assert table["length"].tolist() == [5, 5]
    assert table["accessible_length"].tolist() == [5, 2]
    assert table["accessible_fraction"].tolist() == pytest.approx([1, 0.4])
    assert table["sites"].tolist() == [1, 2]
    assert table["accessible_sites"].tolist() == [1, 1]
    assert table.index.tolist() == [0, 5]


def test_the_summary_of_a_whole_contig_is_one_row():
    table = accessibility_summary(cherries(), MASK)
    assert table.iloc[0].to_dict() == pytest.approx(
        {
            "length": 10,
            "accessible_length": 7,
            "accessible_fraction": 0.7,
            "sites": 3,
            "accessible_sites": 2,
        }
    )


def test_a_site_at_the_end_of_an_interval_is_not_accessible():
    tables = cherries().dump_tables()
    tables.sites.clear()
    tables.mutations.clear()
    for position in (0, 4, 5, 9):
        tables.sites.add_row(position, "0")
    ts = tables.tree_sequence()
    table = accessibility_summary(ts, [(0, 5), (9, 10)])
    # 0 and 4 are inside [0, 5), 5 is the end of it, 9 starts [9, 10).
    assert table["accessible_sites"].tolist() == [3]
    assert table["sites"].tolist() == [4]


def test_a_tree_sequence_without_sites_has_none_to_count():
    ts = two_trees()
    table = accessibility_summary(ts, [(0, 5)], windows=2)
    assert table["sites"].tolist() == [0, 0]
    assert table["accessible_length"].tolist() == [5, 0]


def test_a_site_before_the_first_interval_is_not_accessible():
    table = accessibility_summary(cherries(), [(5, 10)])
    assert table["sites"].tolist() == [3]
    assert table["accessible_sites"].tolist() == [2]
