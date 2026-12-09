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
def sample_sets(ts):
    samples = ts.samples()
    return {
        "x": list(samples[:4]),
        "y": list(samples[4:10]),
        "z": [samples[-1]],
    }


def test_window_breakpoints_int(ts):
    bp = window_breakpoints(ts, 4)
    assert len(bp) == 5
    assert bp[0] == 0
    assert bp[-1] == ts.sequence_length


def test_window_breakpoints_array_and_none(ts):
    explicit = [0, ts.sequence_length / 2, ts.sequence_length]
    assert window_breakpoints(ts, explicit).tolist() == explicit
    assert window_breakpoints(ts, None).tolist() == [0, ts.sequence_length]


def test_window_breakpoints_invalid(ts):
    with pytest.raises(ValueError, match="at least 1"):
        window_breakpoints(ts, 0)
    with pytest.raises(ValueError, match="Windows must be"):
        window_breakpoints(ts, [0, 1])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_window_breakpoints_non_finite(bad):
    short_ts = tskit.Tree.generate_balanced(4).tree_sequence
    with pytest.raises(ValueError, match="finite"):
        window_breakpoints(short_ts, [0.0, bad, 1.0])
    assert window_breakpoints(short_ts, [0.0, 0.5, 1.0]).tolist() == [
        0.0,
        0.5,
        1.0,
    ]


@pytest.mark.parametrize("stat", ["diversity", "Tajimas_D"])
def test_windowed_stat_matches_tskit(ts, sample_sets, stat):
    df = windowed_stat(ts, sample_sets, stat=stat, windows=5)
    bp = np.linspace(0, ts.sequence_length, 6)
    expected = getattr(ts, stat)(
        list(sample_sets.values()), windows=bp, mode="site"
    )
    assert df.columns.tolist() == ["x", "y", "z"]
    assert df.index.tolist() == bp[:-1].tolist()
    np.testing.assert_allclose(df.to_numpy(), expected)


def test_windowed_stat_single_set_and_single_window(ts, sample_sets):
    df = windowed_stat(ts, {"x": sample_sets["x"]}, windows=None)
    expected = ts.diversity(
        [sample_sets["x"]], windows=[0, ts.sequence_length], mode="site"
    )
    assert df.shape == (1, 1)
    assert df.index.tolist() == [0.0]
    np.testing.assert_allclose(df.to_numpy(), expected.reshape(1, 1))


def test_windowed_stat_branch_mode():
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    df = windowed_stat(
        ts, {"a": [0, 1], "b": [2, 3]}, windows=2, mode="branch"
    )
    expected = ts.diversity(
        [[0, 1], [2, 3]], windows=[0, 0.5, 1], mode="branch"
    )
    assert df.shape == (2, 2)
    # Branch mode is non-zero here; site mode gives zeros (no mutations),
    # so this fails if `mode` is not forwarded.
    assert np.all(expected > 0)
    np.testing.assert_allclose(df.to_numpy(), expected)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"stat": "Fst"}, "Unsupported statistic"),
        ({"sample_sets": {}}, "At least one sample set"),
        ({"sample_sets": {"a": []}}, "is empty"),
    ],
)
def test_windowed_stat_errors(ts, sample_sets, kwargs, message):
    args = {"sample_sets": sample_sets, **kwargs}
    with pytest.raises(ValueError, match=message):
        windowed_stat(ts, **args)


@pytest.mark.parametrize("stat", ["Fst", "divergence"])
def test_windowed_pairwise_stat_matches_tskit(ts, sample_sets, stat):
    pairs = [("x", "y"), ("z", "x")]
    df = windowed_pairwise_stat(ts, sample_sets, pairs, stat=stat, windows=3)
    bp = np.linspace(0, ts.sequence_length, 4)
    expected = getattr(ts, stat)(
        list(sample_sets.values()),
        indexes=[(0, 1), (2, 0)],
        windows=bp,
        mode="site",
    )
    assert df.columns.tolist() == pairs
    np.testing.assert_allclose(df.to_numpy(), expected)


def test_windowed_pairwise_stat_single_pair(ts, sample_sets):
    df = windowed_pairwise_stat(ts, sample_sets, [("x", "y")], windows=3)
    expected = ts.Fst(
        [sample_sets["x"], sample_sets["y"]],
        indexes=[(0, 1)],
        windows=np.linspace(0, ts.sequence_length, 4),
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
def test_windowed_pairwise_stat_errors(ts, sample_sets, kwargs, message):
    with pytest.raises(ValueError, match=message):
        windowed_pairwise_stat(ts, sample_sets, **kwargs)
