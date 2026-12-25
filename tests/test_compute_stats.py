"""Tests for tseda.compute.stats."""

import itertools

import numpy as np
import pandas as pd
import pytest

from tseda.compute import (
    curve_labels,
    outlier_windows,
    sample_set_pairs,
    window_breakpoints,
    windowed_pairwise_stat,
    windowed_stat,
    windows_from_size,
    zscore,
)


@pytest.fixture
def sample_sets():
    return {"x": [0, 1, 2, 3], "y": [4, 5, 6, 7], "z": [1, 5]}


def test_window_breakpoints_int(small_ts):
    bp = window_breakpoints(small_ts, 4)
    assert len(bp) == 5
    assert bp[0] == 0
    assert bp[-1] == small_ts.sequence_length


def test_windows_from_size_divides_the_sequence_equally(small_ts):
    assert windows_from_size(small_ts, 25).tolist() == [0, 25, 50, 75, 100]
    # 100 / 30 gives three windows of equal width, not of width 30.
    bp = windows_from_size(small_ts, 30)
    assert len(bp) == 4
    assert bp[0] == 0
    assert bp[-1] == 100
    np.testing.assert_allclose(np.diff(bp), 100 / 3)


@pytest.mark.parametrize("size", [100, 100.0, 1000, 1e9])
def test_windows_from_size_at_least_the_sequence_gives_one_window(
    small_ts, size
):
    assert windows_from_size(small_ts, size).tolist() == [0, 100]


@pytest.mark.parametrize("size", [0, -5, float("nan"), float("inf")])
def test_windows_from_size_rejects_bad_sizes(small_ts, size):
    with pytest.raises(ValueError, match="finite and positive"):
        windows_from_size(small_ts, size)


@pytest.mark.parametrize("size", [10**20, 1e20])
def test_windows_from_size_accepts_huge_sizes(small_ts, size):
    assert windows_from_size(small_ts, size).tolist() == [0, 100]


def test_windows_from_size_can_be_used_for_a_statistic(small_ts, sample_sets):
    df = windowed_stat(
        small_ts, sample_sets, windows=windows_from_size(small_ts, 50)
    )
    assert df.index.tolist() == [0, 50]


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


@pytest.mark.parametrize(
    "keys",
    [[None, 1], [9007199254740993, 0.5], [(1, 2), (3, 4)]],
)
def test_windowed_stat_keeps_keys_as_given(small_ts, keys):
    sets = dict(zip(keys, ([0, 1, 2, 3], [4, 5, 6, 7]), strict=True))
    df = windowed_stat(small_ts, sets, windows=2)
    assert df.columns.tolist() == keys
    assert df.columns.get_loc(keys[1]) == 1


def test_sample_set_pairs_names_every_combination_in_order():
    pairs = sample_set_pairs({3: "CHB", 1: "YRI", 2: "CEU"})
    assert pairs == {
        "CHB & YRI": (3, 1),
        "CHB & CEU": (3, 2),
        "YRI & CEU": (1, 2),
    }


@pytest.mark.parametrize("names", [{}, {0: "only"}])
def test_sample_set_pairs_needs_two_sets(names):
    assert sample_set_pairs(names) == {}


def test_sample_set_pairs_tells_equal_labels_apart():
    # "a & b" + "c" and "a" + "b & c" would both read "a & b & c".
    pairs = sample_set_pairs({0: "a & b", 1: "c", 2: "a", 3: "b & c"})
    assert len(pairs) == 6
    assert pairs["a & b & c (0, 1)"] == (0, 1)
    assert pairs["a & b & c (2, 3)"] == (2, 3)
    assert pairs["a & b & a"] == (0, 2)


def test_sample_set_pairs_keeps_every_pair_when_a_suffixed_label_is_taken():
    # The pair (0, 1) reads "a & b & c", which another pair also reads; with
    # the ids added it would equal the plain label of the pair (0, 4).
    names = {0: "a & b", 1: "c", 2: "a", 3: "b & c", 4: "c (0, 1)"}
    pairs = sample_set_pairs(names)
    assert len(pairs) == 10
    assert sorted(pairs.values()) == sorted(itertools.combinations(names, 2))
    assert pairs["a & b & c (0, 1)"] == (0, 4)


def test_curve_labels_name_sets_and_pairs():
    labels = curve_labels({0: "x", 1: "y"}, [(0, 0), (1, 1), (0, 1)])
    assert labels == {(0, 0): "x", (1, 1): "y", (0, 1): "x & y"}


def test_curve_labels_add_the_keys_to_shared_labels_only():
    names = {0: "A", 1: "B", 2: "A & B", 3: "C"}
    labels = curve_labels(names, [(0, 0), (2, 2), (3, 3), (0, 1)])
    assert labels == {
        (0, 0): "A",
        (2, 2): "A & B (2)",
        (3, 3): "C",
        (0, 1): "A & B (0, 1)",
    }


def test_curve_labels_stay_distinct_when_a_suffixed_label_is_taken():
    names = {0: "A", 1: "B", 2: "A & B", 3: "A & B (2)"}
    labels = curve_labels(names, [(2, 2), (0, 1), (3, 3)])
    assert len(set(labels.values())) == 3
    assert labels[(3, 3)] == "A & B (2)"


def test_outlier_windows_mark_the_tails_of_each_column():
    values = np.arange(100, dtype=float)
    df = pd.DataFrame({"a": values, "b": values[::-1] * 10}, index=values)
    marked = outlier_windows(df, tail=0.05)
    assert marked.index.equals(df.index)
    assert list(marked.columns) == ["a", "b"]
    assert marked.dtypes.eq(bool).all()
    # Quantiles are per column: the 5% lowest and 5% highest of each.
    assert marked["a"].sum() == marked["b"].sum() == 10
    assert marked["a"].iloc[[0, 1, 2, 3, 4, 95, 96, 97, 98, 99]].all()
    assert marked["b"].iloc[[0, 1, 2, 3, 4, 95, 96, 97, 98, 99]].all()


def test_outlier_windows_use_the_distribution_of_their_own_column():
    # 100 is extreme within "a" but ordinary within "b".
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 100.0],
            "b": [100.0, 101.0, 102.0, 103.0, 100.0],
        }
    )
    marked = outlier_windows(df, tail=0.1)
    assert marked["a"].tolist() == [True, False, False, False, True]
    assert marked["b"].tolist() == [False, False, False, True, False]


def test_outlier_windows_ignore_missing_and_infinite_values():
    df = pd.DataFrame(
        {"a": [np.nan, np.inf, -np.inf, 1.0, 2.0, 3.0, 4.0, 5.0]}
    )
    marked = outlier_windows(df, tail=0.2)
    assert not marked["a"].iloc[:3].any()
    assert marked["a"].iloc[3:].tolist() == [True, False, False, False, True]


def test_outlier_windows_of_flat_or_empty_columns_are_none():
    df = pd.DataFrame({"flat": [2.0] * 5, "empty": [np.nan] * 5})
    assert not outlier_windows(df).to_numpy().any()


@pytest.mark.parametrize("tail", [0, -0.1, 0.5, 0.7, float("nan")])
def test_outlier_windows_reject_a_bad_tail(tail):
    with pytest.raises(ValueError, match="tail"):
        outlier_windows(pd.DataFrame({"a": [1.0, 2.0]}), tail=tail)


def test_zscore_gives_each_column_mean_zero_and_deviation_one():
    values = np.arange(10, dtype=float)
    df = pd.DataFrame({"a": values, "b": values[::-1] * 10 + 5}, index=values)
    z = zscore(df)
    assert z.index.equals(df.index)
    assert list(z.columns) == ["a", "b"]
    assert z.mean().to_numpy() == pytest.approx([0, 0], abs=1e-12)
    assert z.std(ddof=0).to_numpy() == pytest.approx([1, 1])
    # Columns are independent and keep their order of values.
    assert z["a"].tolist() == pytest.approx(
        ((values - 4.5) / np.sqrt(8.25)).tolist()
    )
    assert z["b"].tolist() == pytest.approx(z["a"].tolist()[::-1])


def test_zscore_leaves_missing_and_infinite_values_out_of_the_statistics():
    df = pd.DataFrame({"a": [np.nan, np.inf, -np.inf, 1.0, 2.0, 3.0]})
    z = zscore(df)["a"]
    assert z.iloc[:3].isna().all()
    assert z.iloc[3:].tolist() == pytest.approx([-1.224744871, 0, 1.224744871])


def test_zscore_of_flat_or_empty_columns_is_missing():
    df = pd.DataFrame(
        {"flat": [2.0] * 4, "empty": [np.nan] * 4, "one": [3.0, np.nan] * 2}
    )
    assert zscore(df).isna().all().all()


def test_zscore_does_not_change_its_input():
    df = pd.DataFrame({"a": [1.0, 2.0, 4.0]})
    before = df.copy()
    zscore(df)
    pd.testing.assert_frame_equal(df, before)
    assert zscore(df).iloc[:, 0].dtype == float


def test_zscore_of_no_windows_is_empty():
    df = pd.DataFrame({"a": pd.Series([], dtype=float)})
    pd.testing.assert_frame_equal(zscore(df), df)


@pytest.mark.parametrize("scale", [1e-200, 1e200, 1e-300, 1e300])
def test_zscore_does_not_depend_on_the_size_of_the_values(scale):
    df = pd.DataFrame({"a": np.array([1.0, 2.0]) * scale})
    assert zscore(df)["a"].tolist() == pytest.approx([-1.0, 1.0])


@pytest.mark.parametrize("value", [0.1, 0.3, 1e-200, 1e200, -2.2])
def test_zscore_of_equal_values_is_missing_whatever_the_rounding(value):
    # The mean of equal values need not equal them, so the deviation could
    # come out as a rounding error rather than zero.
    df = pd.DataFrame({"a": [value] * 3 + [np.nan]})
    assert zscore(df)["a"].isna().all()


@pytest.mark.parametrize("start", [1.0, 0.1, 1e-200, 1e200, -3.3])
def test_zscore_keeps_values_that_differ_by_one_step(start):
    df = pd.DataFrame({"a": [start, np.nextafter(start, np.inf)]})
    assert zscore(df)["a"].tolist() == pytest.approx([-1.0, 1.0])


def test_zscore_of_values_at_both_ends_of_the_float_range():
    df = pd.DataFrame({"a": [-1.7e308, 0.0, 1.7e308]})
    z = zscore(df)["a"]
    assert z.tolist() == pytest.approx([-1.224744871, 0, 1.224744871])


@pytest.mark.parametrize("start", [1e-200, 1e300, 0.1, -3.3])
def test_zscore_of_three_consecutive_floats_is_exact(start):
    # Dividing by the maximum would round the smaller values; scaling by a
    # power of two does not.
    middle = np.nextafter(start, np.inf)
    last = np.nextafter(middle, np.inf)
    df = pd.DataFrame({"a": [start, middle, last]})
    z = zscore(df)["a"]
    assert z.tolist() == pytest.approx([-1.224744871, 0, 1.224744871])
