"""Tests for tseda.compute.stats."""

import numpy as np
import pytest
import tskit

from tseda.compute import (
    window_breakpoints,
    windowed_pairwise_stat,
    windowed_stat,
)


@pytest.fixture
def small_ts():
    """Balanced tree, 8 samples, length 100, with five mutations.

    Sites at 10, 30, 50, 70 and 90 give every window used below at
    least one segregating site, so site-mode statistics are not zero.
    """
    base = tskit.Tree.generate_balanced(8, span=100).tree_sequence
    tables = base.dump_tables()
    for position, node in [(10, 0), (30, 8), (50, 12), (70, 10), (90, 3)]:
        site = tables.sites.add_row(position=position, ancestral_state="0")
        tables.mutations.add_row(site=site, node=node, derived_state="1")
    return tables.tree_sequence()


@pytest.fixture
def sample_sets():
    return {"x": [0, 1, 2, 3], "y": [4, 5, 6, 7], "z": [1, 5]}


def test_window_breakpoints_int(small_ts):
    bp = window_breakpoints(small_ts, 4)
    assert len(bp) == 5
    assert bp[0] == 0
    assert bp[-1] == small_ts.sequence_length


def test_window_breakpoints_array_and_none(small_ts):
    explicit = [0, small_ts.sequence_length / 2, small_ts.sequence_length]
    assert window_breakpoints(small_ts, explicit).tolist() == explicit
    assert window_breakpoints(small_ts, None).tolist() == [
        0,
        small_ts.sequence_length,
    ]


def test_window_breakpoints_invalid(small_ts):
    with pytest.raises(ValueError, match="at least 1"):
        window_breakpoints(small_ts, 0)
    with pytest.raises(ValueError, match="Windows must be"):
        window_breakpoints(small_ts, [0, 1])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_window_breakpoints_non_finite(small_ts, bad):
    with pytest.raises(ValueError, match="finite"):
        window_breakpoints(small_ts, [0.0, bad, 100.0])
    assert window_breakpoints(small_ts, [0.0, 50.0, 100.0]).tolist() == [
        0.0,
        50.0,
        100.0,
    ]


def test_window_breakpoints_unsigned_dtype(small_ts):
    descending = np.array([0, 80, 20, 100], dtype=np.uint64)
    with pytest.raises(ValueError, match="increasing"):
        window_breakpoints(small_ts, descending)
    ascending = np.array([0, 20, 80, 100], dtype=np.uint64)
    assert window_breakpoints(small_ts, ascending).tolist() == [0, 20, 80, 100]


@pytest.mark.parametrize("stat", ["diversity", "Tajimas_D"])
def test_windowed_stat_matches_tskit(small_ts, sample_sets, stat):
    df = windowed_stat(small_ts, sample_sets, stat=stat, windows=5)
    bp = np.linspace(0, small_ts.sequence_length, 6)
    expected = getattr(small_ts, stat)(
        list(sample_sets.values()), windows=bp, mode="site"
    )
    assert df.columns.tolist() == ["x", "y", "z"]
    assert df.index.tolist() == bp[:-1].tolist()
    np.testing.assert_allclose(df.to_numpy(), expected)


def test_windowed_stat_single_set_and_single_window(small_ts, sample_sets):
    df = windowed_stat(small_ts, {"x": sample_sets["x"]}, windows=None)
    expected = small_ts.diversity(
        [sample_sets["x"]], windows=[0, small_ts.sequence_length], mode="site"
    )
    assert df.shape == (1, 1)
    assert df.index.tolist() == [0.0]
    np.testing.assert_allclose(df.to_numpy(), expected.reshape(1, 1))


def test_windowed_stat_branch_mode(small_ts, sample_sets):
    two_sets = {k: sample_sets[k] for k in ("x", "y")}
    df = windowed_stat(small_ts, two_sets, windows=2, mode="branch")
    bp = [0, 50, 100]
    expected = small_ts.diversity(list(two_sets.values()), bp, mode="branch")
    site_values = small_ts.diversity(list(two_sets.values()), bp, mode="site")
    assert df.shape == (2, 2)
    # Fails if `mode` is not forwarded: the two modes differ on this tree.
    assert not np.allclose(expected, site_values)
    np.testing.assert_allclose(df.to_numpy(), expected)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"stat": "Fst"}, "Unsupported statistic"),
        ({"sample_sets": {}}, "At least one sample set"),
        ({"sample_sets": {"a": []}}, "is empty"),
    ],
)
def test_windowed_stat_errors(small_ts, sample_sets, kwargs, message):
    args = {"sample_sets": sample_sets, **kwargs}
    with pytest.raises(ValueError, match=message):
        windowed_stat(small_ts, **args)


@pytest.mark.parametrize("stat", ["Fst", "divergence"])
def test_windowed_pairwise_stat_matches_tskit(small_ts, sample_sets, stat):
    pairs = [("x", "y"), ("z", "x")]
    df = windowed_pairwise_stat(
        small_ts, sample_sets, pairs, stat=stat, windows=3
    )
    bp = np.linspace(0, small_ts.sequence_length, 4)
    expected = getattr(small_ts, stat)(
        list(sample_sets.values()),
        indexes=[(0, 1), (2, 0)],
        windows=bp,
        mode="site",
    )
    assert df.columns.tolist() == pairs
    np.testing.assert_allclose(df.to_numpy(), expected)


def test_windowed_pairwise_stat_single_pair(small_ts, sample_sets):
    df = windowed_pairwise_stat(small_ts, sample_sets, [("x", "y")], windows=3)
    expected = small_ts.Fst(
        [sample_sets["x"], sample_sets["y"]],
        indexes=[(0, 1)],
        windows=np.linspace(0, small_ts.sequence_length, 4),
        mode="site",
    )
    assert df.shape == (3, 1)
    assert df.columns.tolist() == [("x", "y")]
    np.testing.assert_allclose(df.to_numpy(), expected)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"pairs": []}, "At least one pair"),
        ({"pairs": [("x", "nope")]}, "Unknown sample set"),
        ({"pairs": [("x", "y")], "stat": "diversity"}, "Unsupported"),
    ],
)
def test_windowed_pairwise_stat_errors(small_ts, sample_sets, kwargs, message):
    with pytest.raises(ValueError, match=message):
        windowed_pairwise_stat(small_ts, sample_sets, **kwargs)
