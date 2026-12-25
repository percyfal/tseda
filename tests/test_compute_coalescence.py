"""Tests for the coalescence rates."""

import math

import numpy as np
import pandas as pd
import pytest
import tskit

from tseda.compute import (
    pair_coalescence_rate,
    relative_cross_rate,
    time_breaks,
)

SETS = {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}


@pytest.fixture
def calibrated_ts():
    """Balanced tree of 8 samples: nodes at 1 (pairs), 2 (fours), 3 (root)."""
    ts = tskit.Tree.generate_balanced(8, span=100).tree_sequence
    tables = ts.dump_tables()
    tables.time_units = "generations"
    return tables.tree_sequence()


def test_the_breaks_start_at_the_sample_age_and_end_at_infinity(
    calibrated_ts,
):
    breaks = time_breaks(calibrated_ts, num_bins=2)
    assert breaks.tolist() == [0.0, 1.0, 3.0, math.inf]


def test_the_breaks_are_equally_wide_on_a_log_axis():
    ts = tskit.Tree.generate_balanced(64).tree_sequence
    breaks = time_breaks(ts, num_bins=5)
    assert len(breaks) == 7
    ratios = breaks[2:-1] / breaks[1:-2]
    assert np.allclose(ratios, ratios[0])
    assert breaks[-2] == ts.max_time


def test_one_bin_runs_to_the_oldest_node(calibrated_ts):
    breaks = time_breaks(calibrated_ts, num_bins=1)
    assert breaks.tolist() == [0.0, 3.0, math.inf]


@pytest.fixture
def mixed_ages_ts(calibrated_ts):
    """Samples 0 to 3 have age 10, samples 4 to 7 age 0, nodes are older."""
    tables = calibrated_ts.dump_tables()
    times = tables.nodes.time
    times[:4] = 10.0
    times[8:] += 20.0
    tables.nodes.time = times
    tables.sort()
    return tables.tree_sequence()


def test_the_breaks_start_at_the_age_of_the_selected_samples(mixed_ages_ts):
    breaks = time_breaks(mixed_ages_ts, num_bins=2, samples=[0, 1, 2, 3])
    assert breaks[0] == 10.0
    assert breaks[-2] == mixed_ages_ts.max_time
    assert time_breaks(mixed_ages_ts, samples=[4, 5, 6, 7])[0] == 0.0


def test_samples_of_different_ages_are_refused(mixed_ages_ts):
    with pytest.raises(ValueError, match="same age"):
        time_breaks(mixed_ages_ts)
    with pytest.raises(ValueError, match="At least one sample"):
        time_breaks(mixed_ages_ts, samples=[])


def test_the_default_breaks_follow_the_samples_of_the_sets(mixed_ages_ts):
    rates = pair_coalescence_rate(mixed_ages_ts, {"a": [0, 1, 2, 3]})
    assert rates.index[0] == 10.0
    with pytest.raises(ValueError, match="same age"):
        pair_coalescence_rate(mixed_ages_ts, SETS)


def test_breaks_start_at_the_age_of_samples_older_than_one():
    tables = tskit.Tree.generate_balanced(8).tree_sequence.dump_tables()
    tables.nodes.time = tables.nodes.time + 10
    breaks = time_breaks(tables.tree_sequence(), num_bins=3)
    assert breaks[0] == 10
    assert len(breaks) == 5
    assert breaks[-2] == 13


def test_too_few_bins_or_a_young_tree_are_refused(calibrated_ts):
    with pytest.raises(ValueError, match="At least one"):
        time_breaks(calibrated_ts, num_bins=0)
    young = tskit.Tree.generate_balanced(2).tree_sequence
    with pytest.raises(ValueError, match="older than"):
        time_breaks(young)


def test_the_rates_within_and_between_sets_follow_the_tree(calibrated_ts):
    pairs = [("a", "a"), ("b", "b"), ("a", "b")]
    rates = pair_coalescence_rate(
        calibrated_ts, SETS, pairs, breaks=[0, 1, 2, math.inf]
    )
    assert rates.index.tolist() == [0.0, 1.0, 2.0]
    assert rates.columns.tolist() == pairs
    # Pairs in a set coalesce at 1 (2 of 6) and at 2 (4 of 6): nothing
    # coalesces before 1, and a third of the pairs coalesce in [1, 2).
    assert rates[("a", "a")].iloc[0] == 0
    assert rates[("a", "a")].iloc[1] == pytest.approx(-math.log(1 - 1 / 3))
    assert rates[("a", "a")].tolist() == rates[("b", "b")].tolist()
    # Pairs between the sets only coalesce at the root, at 3.
    assert rates[("a", "b")].iloc[:2].tolist() == [0, 0]
    assert rates[("a", "b")].iloc[2] == pytest.approx(1.0)


def test_by_default_every_set_is_compared_with_itself(calibrated_ts):
    rates = pair_coalescence_rate(calibrated_ts, SETS)
    assert rates.columns.tolist() == [("a", "a"), ("b", "b")]
    assert rates.shape[0] == len(time_breaks(calibrated_ts)) - 1


def test_one_sample_set_has_one_column(calibrated_ts):
    rates = pair_coalescence_rate(
        calibrated_ts, {"a": SETS["a"]}, breaks=[0, 1, 2, math.inf]
    )
    assert rates.columns.tolist() == [("a", "a")]
    values = rates[("a", "a")].tolist()
    assert values[:2] == pytest.approx([0.0, -math.log(2 / 3)])
    assert values[2] == math.inf


def test_an_uncalibrated_tree_sequence_is_refused():
    tables = tskit.Tree.generate_balanced(8).tree_sequence.dump_tables()
    tables.time_units = tskit.TIME_UNITS_UNCALIBRATED
    ts = tables.tree_sequence()
    with pytest.raises(ValueError, match="calibrated"):
        pair_coalescence_rate(ts, SETS)


@pytest.mark.parametrize(
    ("sets", "pairs", "message"),
    [
        ({}, None, "At least one sample set"),
        ({"a": []}, None, "is empty"),
        ({"a": [0, 1], "b": [1, 2]}, None, "must not overlap"),
        (SETS, [], "At least one pair"),
        (SETS, [("a", "z")], "Unknown sample set"),
    ],
)
def test_wrong_input_is_refused(calibrated_ts, sets, pairs, message):
    with pytest.raises(ValueError, match=message):
        pair_coalescence_rate(calibrated_ts, sets, pairs)


def test_the_relative_cross_rate_divides_by_the_mean_within_rate():
    rates = pd.DataFrame(
        {
            ("a", "a"): [2.0, 0.0, np.nan],
            ("b", "b"): [4.0, 0.0, 4.0],
            ("a", "b"): [1.5, 1.0, 1.0],
        },
        index=[0.0, 1.0, 2.0],
    )
    relative = relative_cross_rate(rates, ("a", "b"))
    assert relative.index.tolist() == [0.0, 1.0, 2.0]
    assert relative.iloc[0] == pytest.approx(0.5)
    assert np.isnan(relative.iloc[1])  # no coalescence within the sets
    assert np.isnan(relative.iloc[2])  # a rate within a set is undefined


def test_the_relative_cross_rate_finds_the_pair_in_either_order():
    rates = pd.DataFrame(
        {("a", "a"): [1.0], ("b", "b"): [1.0], ("b", "a"): [0.5]}
    )
    assert relative_cross_rate(rates, ("a", "b")).tolist() == [0.5]


def test_the_relative_cross_rate_of_the_tree(calibrated_ts):
    pairs = [("a", "a"), ("b", "b"), ("a", "b")]
    rates = pair_coalescence_rate(
        calibrated_ts, SETS, pairs, breaks=[0, 1, 2, math.inf]
    )
    relative = relative_cross_rate(rates, ("a", "b"))
    # Nothing coalesces within the sets before 1, so the first bin has no
    # ratio; in [1, 2) the sets coalesce within but not between.
    assert np.isnan(relative.iloc[0])
    assert relative.iloc[1] == 0.0
    # The last bin of the sets within is infinite: no ratio.
    assert np.isnan(relative.iloc[2])


def test_the_relative_cross_rate_needs_its_columns():
    rates = pd.DataFrame({("a", "a"): [1.0], ("a", "b"): [1.0]})
    with pytest.raises(ValueError, match="no column"):
        relative_cross_rate(rates, ("a", "b"))
    with pytest.raises(ValueError, match="two different"):
        relative_cross_rate(rates, ("a", "a"))


def test_windowed_rates_are_worked_out_for_each_window_bin_and_pair(
    two_tree_ts,
):
    sets = {"a": [0, 1], "b": [2, 3]}
    rates = pair_coalescence_rate(
        two_tree_ts,
        sets,
        pairs=[("a", "a"), ("a", "b")],
        breaks=[0, 1, 2, math.inf],
        windows=[0, 50, 100],
    )
    assert rates.index.tolist() == [
        (0.0, 0.0),
        (0.0, 1.0),
        (0.0, 2.0),
        (50.0, 0.0),
        (50.0, 1.0),
        (50.0, 2.0),
    ]
    nan, inf, ln2 = math.nan, math.inf, math.log(2)
    # Within a: the only pair joins at 1 in the first window and at 2 in the
    # second. Between a and b: all four pairs join at 2 in the first window;
    # two join at 1 and two at 2 in the second, so the hazard in [1, 2) is
    # -log(1 - 2 / 4).
    np.testing.assert_allclose(
        rates[("a", "a")].to_numpy(), [0, inf, nan, 0, 0, inf]
    )
    np.testing.assert_allclose(
        rates[("a", "b")].to_numpy(), [0, 0, inf, 0, ln2, inf]
    )
