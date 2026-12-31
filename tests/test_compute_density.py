"""Tests for the density estimates."""

import importlib

import numpy as np
import pandas as pd
import pytest

import tseda.compute.stats as stats_module
from tseda.compute import (
    density,
    mask_inaccessible,
    silverman_bandwidth,
    violin_outlines,
    window_densities,
    windowed_stat,
    windows_from_size,
    zscore,
)

# `tseda.compute.density` is also the name of a function there.
density_module = importlib.import_module("tseda.compute.density")


@pytest.fixture
def sample():
    return np.random.default_rng(1).normal(loc=5.0, scale=2.0, size=2000)


def test_the_density_integrates_to_one(sample):
    x, y = density(sample, points=400)
    area = np.sum((y[1:] + y[:-1]) / 2 * np.diff(x))
    assert area == pytest.approx(1.0, abs=0.01)


def test_the_density_peaks_near_the_mode(sample):
    x, y = density(sample)
    assert x[np.argmax(y)] == pytest.approx(5.0, abs=0.5)


def test_the_grid_goes_beyond_the_data_by_cut_bandwidths(sample):
    width = silverman_bandwidth(sample)
    x, _ = density(sample, cut=3)
    assert x[0] == pytest.approx(sample.min() - 3 * width)
    assert x[-1] == pytest.approx(sample.max() + 3 * width)


def test_without_a_cut_the_grid_stays_within_the_data(sample):
    x, _ = density(sample, cut=0)
    assert x[0] == sample.min()
    assert x[-1] == sample.max()


def test_a_given_bandwidth_is_used():
    values = [0.0, 1.0, 2.0, 3.0]
    _, narrow = density(values, bandwidth=0.1, cut=0)
    _, wide = density(values, bandwidth=2.0, cut=0)
    assert narrow.max() > wide.max()


def test_values_that_are_not_finite_are_left_out():
    clean = density([1.0, 2.0, 4.0], points=10)
    dirty = density([1.0, np.nan, 2.0, np.inf, 4.0, -np.inf], points=10)
    np.testing.assert_allclose(clean[0], dirty[0])
    np.testing.assert_allclose(clean[1], dirty[1])


@pytest.mark.parametrize(
    "values", [[], [1.0], [3.0, 3.0, 3.0], [np.nan, np.nan]]
)
def test_there_is_no_density_without_two_different_values(values):
    x, y = density(values)
    assert x.size == 0
    assert y.size == 0


def test_the_input_is_not_modified():
    values = np.array([1.0, np.nan, 3.0])
    density(values)
    assert np.isnan(values[1])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"points": 1}, "at least two points"),
        ({"cut": -1}, "cannot be negative"),
        ({"bandwidth": 0}, "must be positive"),
        ({"bandwidth": float("nan")}, "must be positive"),
        ({"bandwidth": float("inf")}, "must be positive"),
    ],
)
def test_bad_options_are_refused(options, message):
    with pytest.raises(ValueError, match=message):
        density([1.0, 2.0, 3.0], **options)


def test_the_bandwidth_follows_silvermans_rule():
    values = np.arange(100.0)
    spread = values.std(ddof=1)
    expected = 0.9 * spread * 100 ** (-0.2)
    assert silverman_bandwidth(values) == pytest.approx(expected, rel=0.01)


def test_a_sample_with_no_spread_in_the_middle_uses_the_deviation():
    values = np.array([0.0] * 50 + [1.0, 2.0, 5.0])
    assert silverman_bandwidth(values) > 0


def test_a_violin_outline_per_column_with_width_one_at_its_peak():
    table = pd.DataFrame(
        {"a": [1.0, 2.0, 2.0, 3.0, 2.5], "b": [10.0, 11.0, 14.0, 12.0, 11.5]}
    )
    outline = violin_outlines(table, points=20)
    assert outline["series"].unique().tolist() == ["a", "b"]
    for _, part in outline.groupby("series"):
        assert part["width"].max() == pytest.approx(1.0)
        assert len(part) == 20
        assert part["width"].min() >= 0


def test_a_violin_stays_within_the_values_of_its_series():
    table = pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [10.0, 20.0, 30.0]})
    outline = violin_outlines(table)
    first = outline[outline["series"] == "a"]["value"]
    assert first.min() == 1.0
    assert first.max() == 4.0


def test_a_series_without_a_density_has_no_violin():
    table = pd.DataFrame({"a": [1.0, 2.0, 4.0], "flat": [5.0] * 3})
    outline = violin_outlines(table)
    assert outline["series"].unique().tolist() == ["a"]


def test_no_violins_gives_an_empty_table_with_the_columns():
    table = pd.DataFrame({"flat": [5.0] * 3})
    outline = violin_outlines(table)
    assert outline.empty
    assert list(outline.columns) == ["series", "value", "width"]


def test_the_column_labels_may_be_numbers():
    table = pd.DataFrame({7: [1.0, 2.0, 4.0]})
    assert violin_outlines(table)["series"].unique().tolist() == [7]


def test_tuple_names_label_the_violins():
    table = pd.DataFrame({("a", "b"): [1.0, 2.0, 4.0, 3.0]})
    outline = violin_outlines(table, points=5)
    assert len(outline) == 5
    assert set(outline["series"]) == {("a", "b")}


SETS = {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}
PAIRS = {"a": [0, 1], "b": [2, 3]}


def test_window_densities_has_a_panel_for_each_mode_and_window_size(
    varied_ts,
):
    table = window_densities(
        varied_ts,
        PAIRS,
        modes=["site", "branch"],
        window_sizes=[50, 75],
    )
    assert table.columns.tolist() == ["mode", "window_size", "set", "x", "y"]
    panels = table[["mode", "window_size"]].drop_duplicates()
    assert [tuple(row) for row in panels.to_numpy()] == [
        ("site", 50),
        ("site", 75),
        ("branch", 50),
        ("branch", 75),
    ]


def test_window_densities_is_the_density_of_the_window_values(small_ts):
    table = window_densities(small_ts, SETS, window_sizes=[10], points=50)
    values = windowed_stat(
        small_ts, SETS, windows=windows_from_size(small_ts, 10)
    )
    x, y = density(values["b"], points=50)
    part = table[table["set"] == "b"]
    assert part["x"].to_numpy() == pytest.approx(x)
    assert part["y"].to_numpy() == pytest.approx(y)


def test_window_densities_of_z_scores_is_the_density_of_the_scores(small_ts):
    table = window_densities(
        small_ts, SETS, window_sizes=[10], z_transform=True, points=50
    )
    scores = zscore(
        windowed_stat(small_ts, SETS, windows=windows_from_size(small_ts, 10))
    )
    x, _ = density(scores["a"], points=50)
    assert table[table["set"] == "a"]["x"].to_numpy() == pytest.approx(x)


def test_window_densities_leaves_out_a_set_without_a_density(small_ts):
    # One window: a single value per set, so no density can be estimated.
    table = window_densities(small_ts, SETS, window_sizes=[1000])
    assert table.empty
    assert table.columns.tolist() == ["mode", "window_size", "set", "x", "y"]


def test_window_densities_refuses_an_unknown_statistic(small_ts):
    with pytest.raises(ValueError, match="Unsupported statistic"):
        window_densities(small_ts, SETS, stat="Fst")


# Only the accessible part of the genome.

# The window of 50 to 60 has no accessible sequence.
MASK = [(0, 45), (60, 100)]


def masked_values(ts, **options):
    return windowed_stat(
        ts, SETS, windows=windows_from_size(ts, 10), accessible=MASK, **options
    )


def test_window_densities_uses_the_accessible_window_values(small_ts):
    values = masked_values(small_ts)
    assert values["a"].isna().sum() == 1  # the window without sequence
    table = window_densities(
        small_ts, SETS, window_sizes=[10], points=50, accessible=MASK
    )
    x, y = density(values["a"], points=50)
    part = table[table["set"] == "a"]
    assert part["x"].to_numpy() == pytest.approx(x)
    assert part["y"].to_numpy() == pytest.approx(y)
    whole = window_densities(small_ts, SETS, window_sizes=[10], points=50)
    whole_a = whole[whole["set"] == "a"]["x"].to_numpy()
    assert not np.allclose(part["x"].to_numpy(), whole_a)


def test_window_densities_of_z_scores_counts_the_accessible_windows(small_ts):
    table = window_densities(
        small_ts,
        SETS,
        window_sizes=[10],
        z_transform=True,
        points=50,
        accessible=MASK,
    )
    scores = zscore(masked_values(small_ts))
    x, _ = density(scores["a"], points=50)
    assert table[table["set"] == "a"]["x"].to_numpy() == pytest.approx(x)


def test_all_of_the_sequence_accessible_changes_nothing(small_ts):
    expected = window_densities(small_ts, SETS, window_sizes=[10, 20])
    table = window_densities(
        small_ts, SETS, window_sizes=[10, 20], accessible=[(0, 100)]
    )
    pd.testing.assert_frame_equal(table, expected)


def test_too_few_accessible_windows_leave_no_density(small_ts):
    # One window of 10 has accessible sequence: a single value.
    table = window_densities(
        small_ts, SETS, window_sizes=[10], accessible=[(0, 10)]
    )
    assert table.empty


@pytest.fixture
def mask_calls(monkeypatch):
    """Count the calls of `mask_inaccessible` of the compute modules."""
    calls = []
    original = density_module.mask_inaccessible

    def counting(ts, accessible):
        calls.append(1)
        return original(ts, accessible)

    monkeypatch.setattr(density_module, "mask_inaccessible", counting)
    monkeypatch.setattr(stats_module, "mask_inaccessible", counting)
    return calls


def test_the_tree_sequence_is_masked_once_for_all_the_panels(
    varied_ts, mask_calls
):
    window_densities(
        varied_ts,
        PAIRS,
        modes=["site", "branch"],
        window_sizes=[50, 75],
        accessible=[(0, 100)],
    )
    assert len(mask_calls) == 1


def test_a_masked_tree_sequence_is_not_masked_again(small_ts, mask_calls):
    masked = mask_inaccessible(small_ts, MASK)
    del mask_calls[:]
    table = window_densities(
        masked, SETS, window_sizes=[10], accessible=MASK, masked=True
    )
    expected = window_densities(
        small_ts, SETS, window_sizes=[10], accessible=MASK
    )
    assert len(mask_calls) == 1  # the call that made `expected`
    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize(
    ("intervals", "message"),
    [
        ([(50, 150)], "outside the sequence"),
        ([], "no accessible interval"),
        ([(5, 5)], "end after"),
    ],
)
def test_accessible_intervals_that_cannot_be_used_are_refused(
    small_ts, intervals, message
):
    with pytest.raises(ValueError, match=message):
        window_densities(small_ts, SETS, accessible=intervals)


def test_the_intervals_are_checked_even_if_nothing_is_computed(small_ts):
    with pytest.raises(ValueError, match="outside the sequence"):
        window_densities(
            small_ts,
            SETS,
            modes=[],
            accessible=[(50, 150)],
            masked=True,
        )
