"""Tests for the PCA of samples."""

import numpy as np
import pytest

from tseda.compute import sample_pca

SETS = {"b": [4, 5, 6, 7], "a": [0, 1, 2, 3]}


def test_rows_follow_the_sample_sets_in_order(small_ts):
    scores, eigenvalues = sample_pca(small_ts, SETS, num_components=3)
    assert scores.index.tolist() == [4, 5, 6, 7, 0, 1, 2, 3]
    assert scores["set"].tolist() == ["b"] * 4 + ["a"] * 4
    assert scores.columns.tolist() == ["PC1", "PC2", "PC3", "set"]
    assert eigenvalues.shape == (3,)


def test_the_scores_are_those_of_tskit(small_ts):
    nodes = np.array([4, 5, 6, 7, 0, 1, 2, 3])
    expected = small_ts.pca(
        3, samples=nodes, mode="branch", centre=False, random_seed=7
    )
    scores, eigenvalues = sample_pca(
        small_ts,
        SETS,
        num_components=3,
        centre=False,
        random_seed=7,
    )
    np.testing.assert_allclose(
        scores[["PC1", "PC2", "PC3"]].to_numpy(), expected.factors
    )
    np.testing.assert_allclose(eigenvalues, expected.eigenvalues)


def test_only_the_given_samples_are_used(small_ts):
    first, _ = sample_pca(small_ts, {"a": [0, 1, 2, 3]}, num_components=2)
    both, _ = sample_pca(small_ts, SETS, num_components=2)
    assert first.index.tolist() == [0, 1, 2, 3]
    assert not np.allclose(
        first[["PC1", "PC2"]].to_numpy(),
        both.loc[[0, 1, 2, 3], ["PC1", "PC2"]].to_numpy(),
    )


def test_the_result_is_reproducible(small_ts):
    first = sample_pca(small_ts, SETS)[0]
    second = sample_pca(small_ts, SETS)[0]
    np.testing.assert_array_equal(first.to_numpy(), second.to_numpy())


def test_at_most_one_component_less_than_the_samples(small_ts):
    scores, eigenvalues = sample_pca(
        small_ts, {"a": [0, 1, 2]}, num_components=10
    )
    assert scores.columns.tolist() == ["PC1", "PC2", "set"]
    assert len(eigenvalues) == 2


def test_a_node_in_two_sets_is_refused(small_ts):
    with pytest.raises(ValueError, match="only one sample set"):
        sample_pca(small_ts, {"a": [0, 1], "b": [1, 2]})


def test_a_node_twice_in_a_set_is_refused(small_ts):
    with pytest.raises(ValueError, match="only one sample set"):
        sample_pca(small_ts, {"a": [0, 0, 1]})


def test_a_node_that_is_not_a_sample_is_refused(small_ts):
    internal = small_ts.num_samples  # the first node after the samples
    with pytest.raises(ValueError, match=rf"not samples: \[{internal}\]"):
        sample_pca(small_ts, {"a": [0, 1, internal]})


@pytest.mark.parametrize("sets", [{}, {"a": []}, {"a": [0]}])
def test_fewer_than_two_samples_are_refused(small_ts, sets):
    with pytest.raises(ValueError, match="two samples"):
        sample_pca(small_ts, sets)


def test_at_least_one_component_is_needed(small_ts):
    with pytest.raises(ValueError, match="num_components"):
        sample_pca(small_ts, SETS, num_components=0)
