"""Tests for the PCA of samples in slices of time."""

import numpy as np
import pandas as pd
import pytest
import tskit
from scipy.linalg import orthogonal_procrustes

import tseda.compute.pca as pca_module
from tseda.compute import sample_pca, time_pca, time_slices

# The balanced tree of the `small_ts` fixture: 8 samples at time 0 and
# internal nodes at times 1, 2 and 3 (the root).
ALL = {"all": list(range(8))}
SETS = {"b": [4, 5, 6, 7], "a": [0, 1, 2, 3]}


def test_the_slices_are_equal_parts_of_the_time_to_the_oldest_root(small_ts):
    np.testing.assert_allclose(time_slices(small_ts, 3), [0, 1, 2, 3])
    np.testing.assert_allclose(time_slices(small_ts, 2), [0, 1.5, 3])


def test_a_slice_count_below_one_is_refused(small_ts):
    with pytest.raises(ValueError, match="at least 1"):
        time_slices(small_ts, 0)


def test_there_is_no_time_to_divide_without_branches():
    tables = tskit.TableCollection(sequence_length=10)
    for _ in range(3):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    with pytest.raises(ValueError, match="no time"):
        time_slices(tables.tree_sequence(), 2)


# `sample_pca` in a window of time.


def test_the_branches_of_the_first_slice_are_the_leaf_branches(small_ts):
    # Between 0 and 1 only the eight leaf branches exist, each of length 1,
    # so the relatedness is the identity: the centred matrix has seven
    # equal eigenvalues (the span of 100 times 1), each a seventh of the
    # total variance.
    _, eigenvalues, explained = sample_pca(
        small_ts, ALL, 7, time_window=(0, 1)
    )
    np.testing.assert_allclose(eigenvalues, 100.0, rtol=1e-6)
    np.testing.assert_allclose(explained, 1 / 7, rtol=1e-6)


@pytest.mark.parametrize("window", [(0, 2), (1, 3), (1, 2), (2, 10)])
def test_all_components_explain_the_variance_of_the_window(small_ts, window):
    # The variance of a window is found from the tree cut at its ends, and
    # it is the sum of all the eigenvalues that the PCA finds in it.
    _, _, explained = sample_pca(small_ts, ALL, 7, time_window=window)
    assert explained.sum() == pytest.approx(1, abs=1e-3)


def test_without_centring_the_first_slice_has_eight_equal_shares(small_ts):
    # The relatedness is 100 times the identity, 8 eigenvalues of 100; the
    # seven components that are computed share 7/8 of the variance.
    _, eigenvalues, explained = sample_pca(
        small_ts, ALL, 7, centre=False, time_window=(0, 1)
    )
    np.testing.assert_allclose(eigenvalues, 100.0, rtol=1e-6)
    np.testing.assert_allclose(explained, 1 / 8, rtol=1e-6)


def test_a_window_over_all_time_is_no_window(small_ts):
    everything = sample_pca(small_ts, SETS, 3)
    windowed = sample_pca(small_ts, SETS, 3, time_window=(0, 3))
    np.testing.assert_allclose(everything[1], windowed[1], rtol=1e-6)
    np.testing.assert_allclose(everything[2], windowed[2], rtol=1e-6)


def test_a_window_without_branches_has_no_variance(small_ts):
    _, _, explained = sample_pca(small_ts, ALL, 2, time_window=(3, 4))
    assert np.isnan(explained).all()


@pytest.mark.parametrize("window", [(1, 1), (2, 1), (-1, 2), (1, 2, 3)])
def test_a_window_that_is_not_a_start_and_a_later_end_is_refused(
    small_ts, window
):
    with pytest.raises(ValueError, match="time window"):
        sample_pca(small_ts, ALL, 2, time_window=window)


# `time_pca`.


def test_each_slice_has_its_times_and_its_own_variance(small_ts):
    result = time_pca(small_ts, SETS, [0, 1, 2, 3], num_components=2)
    assert result.slices.to_dict("list") == {
        "start": [0.0, 1.0, 2.0],
        "end": [1.0, 2.0, 3.0],
        "computed": [True, True, True],
        # The last slice has two lineages: one component with variance.
        "num_components": [2, 2, 1],
    }
    assert result.explained.columns.tolist() == ["PC1", "PC2"]
    assert result.explained.index.tolist() == [0, 1, 2]
    # The first slice is as above: seven equal shares.
    np.testing.assert_allclose(result.explained.loc[0], 1 / 7, rtol=1e-6)
    for number, (start, end) in enumerate([(0, 1), (1, 2), (2, 3)]):
        expected = sample_pca(small_ts, SETS, 2, time_window=(start, end))
        np.testing.assert_allclose(
            result.explained.loc[number], expected[2], rtol=1e-9, atol=1e-12
        )


def test_the_scores_hold_every_sample_in_every_slice(small_ts):
    result = time_pca(small_ts, SETS, [0, 1, 2, 3], num_components=2)
    nodes = [4, 5, 6, 7, 0, 1, 2, 3]
    assert result.scores.columns.tolist() == ["PC1", "PC2", "set", "slice"]
    assert result.scores["slice"].tolist() == [0] * 8 + [1] * 8 + [2] * 8
    assert result.scores.index.tolist() == nodes * 3
    assert result.scores["set"].tolist() == (["b"] * 4 + ["a"] * 4) * 3


def test_without_alignment_a_slice_is_its_own_pca(small_ts):
    result = time_pca(
        small_ts, SETS, [0, 1, 2, 3], num_components=2, align=False
    )
    own, _, _ = sample_pca(small_ts, SETS, 2, time_window=(1, 2))
    got = result.scores[result.scores["slice"] == 1]
    np.testing.assert_allclose(got[["PC1", "PC2"]], own[["PC1", "PC2"]])


def test_the_result_is_reproducible(small_ts):
    first = time_pca(small_ts, SETS, [0, 1, 2, 3], num_components=2)
    second = time_pca(small_ts, SETS, [0, 1, 2, 3], num_components=2)
    pd.testing.assert_frame_equal(first.scores, second.scores)


def test_a_slice_without_variance_is_reported_and_left_out(small_ts):
    result = time_pca(small_ts, SETS, [0, 1, 3, 4], num_components=2)
    assert result.slices["computed"].tolist() == [True, True, False]
    assert sorted(result.scores["slice"].unique()) == [0, 1]
    assert result.explained.index.tolist() == [0, 1]


def test_with_no_slice_computed_the_tables_are_empty_with_columns(small_ts):
    result = time_pca(small_ts, SETS, [3, 4, 5], num_components=2)
    assert result.slices["computed"].tolist() == [False, False]
    assert result.scores.empty
    assert result.scores.columns.tolist() == ["PC1", "PC2", "set", "slice"]
    assert result.explained.empty
    assert result.explained.columns.tolist() == ["PC1", "PC2"]


@pytest.mark.parametrize(
    "breakpoints", [[], [1], [-1, 1], [0, 2, 2], [0, 2, 1], [[0, 1], [2, 3]]]
)
def test_breakpoints_must_be_increasing_from_0_and_at_least_two(
    small_ts, breakpoints
):
    with pytest.raises(ValueError, match=r"[Bb]reakpoints"):
        time_pca(small_ts, SETS, breakpoints)


def test_the_errors_of_the_pca_are_raised(small_ts):
    with pytest.raises(ValueError, match="only one sample set"):
        time_pca(small_ts, {"a": [0, 1], "b": [1, 2]}, [0, 1, 2])


# Alignment, with crafted scores in place of the PCA of tskit.

REFERENCE = np.array(
    [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0], [-3.0, -2.0, -1.0]]
)
# A rotation by 90 degrees of the first two axes, with the third flipped.
TURN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def crafted(monkeypatch, per_slice):
    """Make `sample_pca` return the given scores for each slice in turn."""
    calls = iter(per_slice)

    def fake(ts, sample_sets, num_components, centre, seed, window):
        values = next(calls)
        scores = pd.DataFrame(
            values if values is not None else np.zeros((4, 3)),
            index=[0, 1, 2, 3],
            columns=["PC1", "PC2", "PC3"],
        )
        scores["set"] = ["a", "a", "b", "b"]
        share = np.full(3, np.nan) if values is None else np.full(3, 0.2)
        return scores, np.ones(3), share

    monkeypatch.setattr(pca_module, "sample_pca", fake)


def test_a_turned_slice_is_turned_back_onto_the_one_before(
    small_ts, monkeypatch
):
    crafted(monkeypatch, [REFERENCE, REFERENCE @ TURN])
    sets = {"a": [0, 1], "b": [2, 3]}
    result = time_pca(small_ts, sets, [0, 1, 2], num_components=3)
    second = result.scores[result.scores["slice"] == 1]
    np.testing.assert_allclose(
        second[["PC1", "PC2", "PC3"]], REFERENCE, atol=1e-9
    )


def test_the_turn_is_kept_without_alignment(small_ts, monkeypatch):
    crafted(monkeypatch, [REFERENCE, REFERENCE @ TURN])
    sets = {"a": [0, 1], "b": [2, 3]}
    result = time_pca(small_ts, sets, [0, 1, 2], num_components=3, align=False)
    second = result.scores[result.scores["slice"] == 1]
    np.testing.assert_allclose(second[["PC1", "PC2", "PC3"]], REFERENCE @ TURN)


def test_alignment_keeps_the_distances_in_a_slice(small_ts, monkeypatch):
    shape = REFERENCE * np.array([1.0, 0.5, 2.0])
    crafted(monkeypatch, [REFERENCE, shape @ TURN])
    sets = {"a": [0, 1], "b": [2, 3]}
    result = time_pca(small_ts, sets, [0, 1, 2], num_components=3)
    second = result.scores[result.scores["slice"] == 1]
    got = second[["PC1", "PC2", "PC3"]].to_numpy()
    np.testing.assert_allclose(
        np.linalg.norm(got[0] - got[1]), np.linalg.norm(shape[0] - shape[1])
    )


def test_a_slice_is_aligned_to_the_last_slice_that_was_computed(
    small_ts, monkeypatch
):
    crafted(monkeypatch, [REFERENCE, None, REFERENCE @ TURN])
    sets = {"a": [0, 1], "b": [2, 3]}
    result = time_pca(small_ts, sets, [0, 1, 2, 3], num_components=3)
    assert result.slices["computed"].tolist() == [True, False, True]
    third = result.scores[result.scores["slice"] == 2]
    np.testing.assert_allclose(
        third[["PC1", "PC2", "PC3"]], REFERENCE, atol=1e-9
    )


def test_each_slice_is_aligned_to_the_aligned_slice_before_it(
    small_ts, monkeypatch
):
    # The shape changes from slice to slice, so aligning to the slice
    # before, or to the first one, gives different coordinates.
    second = (REFERENCE * np.array([1.0, 0.5, 1.0])) @ TURN
    third = (REFERENCE * np.array([1.0, 0.5, 0.2])) @ TURN.T
    crafted(monkeypatch, [REFERENCE, second, third])

    def aligned_to(values, reference):
        rotation, _ = orthogonal_procrustes(values, reference)
        return values @ rotation

    after_first = aligned_to(second, REFERENCE)
    expected = aligned_to(third, after_first)
    assert not np.allclose(expected, aligned_to(third, REFERENCE))
    sets = {"a": [0, 1], "b": [2, 3]}
    result = time_pca(small_ts, sets, [0, 1, 2, 3], num_components=3)
    got = result.scores[result.scores["slice"] == 2]
    np.testing.assert_allclose(got[["PC1", "PC2", "PC3"]], expected, atol=1e-9)


# Components without variance.


def test_a_slice_with_two_lineages_has_one_component_with_variance(small_ts):
    # Between times 2 and 3 the eight samples are in two lineages (the two
    # halves of the tree), so they vary along one component only.
    result = time_pca(
        small_ts, SETS, [0, 1, 2, 3], num_components=3, align=False
    )
    assert result.slices["num_components"].tolist() == [3, 3, 1]
    last = result.scores[result.scores["slice"] == 2]
    assert last["PC1"].round(6).nunique() == 2
    assert (last[["PC2", "PC3"]] == 0).all().all()
    assert result.explained.loc[2, ["PC2", "PC3"]].eq(0).all()
    assert result.explained.loc[2, "PC1"] == pytest.approx(1.0)


def test_the_noise_of_a_component_without_variance_is_not_used(small_ts):
    # The PCA of tskit gives arbitrary values on a component without
    # variance; they must not be in the scores.
    own, eigenvalues, _ = sample_pca(small_ts, SETS, 3, time_window=(2, 3))
    assert eigenvalues[1] == pytest.approx(0, abs=1e-6)
    assert own["PC2"].round(6).nunique() > 1
    result = time_pca(small_ts, SETS, [0, 2, 3], num_components=3, align=False)
    assert result.scores[result.scores["slice"] == 1]["PC2"].eq(0).all()


def test_alignment_is_not_fitted_to_the_noise(small_ts, monkeypatch):
    # The second slice has one component with variance and noise on the
    # others; without the noise it is the reference, turned.
    noisy = np.array(
        [[3.0, 0.7, -0.4], [0.0, -0.2, 0.9], [0.0, 0.5, 0.1], [-3.0, 0.1, 0.3]]
    )

    def fake(ts, sample_sets, num_components, centre, seed, window):
        values = REFERENCE if window == (0.0, 1.0) else noisy
        scores = pd.DataFrame(
            values, index=[0, 1, 2, 3], columns=["PC1", "PC2", "PC3"]
        )
        scores["set"] = ["a", "a", "b", "b"]
        eigenvalues = (
            np.array([9.0, 4.0, 1.0])
            if window == (0.0, 1.0)
            else (np.array([9.0, 0.0, 0.0]))
        )
        return scores, eigenvalues, eigenvalues / 14

    monkeypatch.setattr(pca_module, "sample_pca", fake)
    sets = {"a": [0, 1], "b": [2, 3]}
    unaligned = time_pca(
        small_ts, sets, [0, 1, 2], num_components=3, align=False
    )
    second = unaligned.scores[unaligned.scores["slice"] == 1]
    np.testing.assert_array_equal(second[["PC2", "PC3"]], 0.0)
    assert unaligned.slices["num_components"].tolist() == [3, 1]
    aligned = time_pca(small_ts, sets, [0, 1, 2], num_components=3)
    padded = second[["PC1", "PC2", "PC3"]].to_numpy()
    rotation, _ = orthogonal_procrustes(padded, REFERENCE)
    got = aligned.scores[aligned.scores["slice"] == 1]
    np.testing.assert_allclose(
        got[["PC1", "PC2", "PC3"]], padded @ rotation, atol=1e-9
    )


# A slice in which the samples are one lineage, with and without centring.


@pytest.mark.parametrize("centre", [True, False])
def test_samples_of_one_lineage_have_no_variance_with_or_without_centring(
    small_ts, centre
):
    # Between times 1 and 2 the samples 0 and 1, which join at time 1, are
    # on one branch: the same point, whatever the centring.
    result = time_pca(
        small_ts,
        {"a": [0, 1]},
        [1, 2],
        num_components=1,
        centre=centre,
    )
    assert result.slices["computed"].tolist() == [False]
    assert result.scores.empty
    assert result.explained.empty


def test_without_centring_a_slice_with_variance_is_still_computed(small_ts):
    result = time_pca(
        small_ts, {"a": [0, 1]}, [0, 1, 2], num_components=1, centre=False
    )
    assert result.slices["computed"].tolist() == [True, False]
    assert result.explained.index.tolist() == [0]


def test_the_zero_coordinates_are_those_before_the_alignment(small_ts):
    # With alignment the rotation over all components mixes the zeroed
    # ones into the others, so they are not 0 afterwards.
    plain = time_pca(small_ts, SETS, [0, 2, 3], num_components=3, align=False)
    aligned = time_pca(small_ts, SETS, [0, 2, 3], num_components=3)
    last = plain.scores[plain.scores["slice"] == 1]
    assert plain.slices["num_components"].tolist() == [3, 1]
    assert last[["PC2", "PC3"]].eq(0).all().all()
    moved = aligned.scores[aligned.scores["slice"] == 1]
    assert not moved[["PC2", "PC3"]].eq(0).all().all()
