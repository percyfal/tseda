"""Tests for the PCA of samples."""

import numpy as np
import pytest
import tskit

from tseda.compute import sample_pca

SETS = {"b": [4, 5, 6, 7], "a": [0, 1, 2, 3]}


def test_rows_follow_the_sample_sets_in_order(small_ts):
    scores, eigenvalues, _ = sample_pca(small_ts, SETS, num_components=3)
    assert scores.index.tolist() == [4, 5, 6, 7, 0, 1, 2, 3]
    assert scores["set"].tolist() == ["b"] * 4 + ["a"] * 4
    assert scores.columns.tolist() == ["PC1", "PC2", "PC3", "set"]
    assert eigenvalues.shape == (3,)


def test_the_scores_are_those_of_tskit(small_ts):
    nodes = np.array([4, 5, 6, 7, 0, 1, 2, 3])
    expected = small_ts.pca(
        3, samples=nodes, mode="branch", centre=False, random_seed=7
    )
    scores, eigenvalues, _ = sample_pca(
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
    first, _, _ = sample_pca(small_ts, {"a": [0, 1, 2, 3]}, num_components=2)
    both, _, _ = sample_pca(small_ts, SETS, num_components=2)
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
    scores, eigenvalues, _ = sample_pca(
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


def dense_eigenvalues(ts, nodes, centre):
    """Return all eigenvalues of the relatedness matrix, largest first."""
    count = len(nodes)
    matrix = ts.genetic_relatedness(
        [[node] for node in nodes],
        indexes=[(i, j) for i in range(count) for j in range(count)],
        mode="branch",
        centre=centre,
        proportion=False,
        span_normalise=False,
    ).reshape(count, count)
    return np.sort(np.linalg.eigvalsh(matrix))[::-1]


@pytest.mark.parametrize("centre", [True, False])
def test_the_variance_explained_is_the_share_of_all_eigenvalues(
    small_ts, centre
):
    _, eigenvalues, explained = sample_pca(small_ts, SETS, centre=centre)
    nodes = [4, 5, 6, 7, 0, 1, 2, 3]
    everything = dense_eigenvalues(small_ts, nodes, centre)
    np.testing.assert_allclose(
        explained, eigenvalues / everything.sum(), rtol=1e-6
    )
    # One component fewer than samples: a share, below 1 but most of it.
    assert 0 < explained.sum() <= 1 + 1e-9
    assert (np.diff(explained) <= 1e-9).all()


def test_all_components_explain_everything_with_a_nonzero_variance(small_ts):
    _, _, explained = sample_pca(small_ts, {"a": list(range(8))}, 7)
    assert explained.sum() == pytest.approx(1, abs=1e-3)


def test_the_variance_explained_is_nan_without_variance(small_ts):
    # Samples without any branch have no variance to share.
    tables = tskit.TableCollection(sequence_length=10)
    for _ in range(3):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    ts = tables.tree_sequence()
    _, _, explained = sample_pca(ts, {"a": [0, 1, 2]}, 1)
    assert np.isnan(explained).all()


def test_the_variance_is_explained_also_with_uncalibrated_time(small_ts):
    tables = small_ts.dump_tables()
    tables.time_units = tskit.TIME_UNITS_UNCALIBRATED
    uncalibrated = tables.tree_sequence()
    reference = sample_pca(small_ts, SETS)
    _, eigenvalues, explained = sample_pca(uncalibrated, SETS)
    np.testing.assert_allclose(explained, reference[2])
    np.testing.assert_allclose(eigenvalues, reference[1])
    assert np.isfinite(explained).all()


@pytest.mark.parametrize("centre", [True, False])
def test_the_variance_explained_of_a_part_of_the_samples(small_ts, centre):
    sets = {"a": [0, 2, 5], "b": [6, 7, 1]}
    _, eigenvalues, explained = sample_pca(
        small_ts, sets, num_components=4, centre=centre
    )
    nodes = [0, 2, 5, 6, 7, 1]
    everything = dense_eigenvalues(small_ts, nodes, centre)
    np.testing.assert_allclose(
        explained, eigenvalues / everything.sum(), rtol=1e-6
    )
