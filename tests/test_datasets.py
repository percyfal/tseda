"""Tests for the example data sets, which download from local files."""

import hashlib
from dataclasses import replace

import pytest

from tseda import datasets
from tseda.datasets import DATASETS, Dataset, fetch, sha256_of

CONTENT = b"a small stand-in for a data set\n" * 100


def make_dataset(tmp_path, content=CONTENT, sha256=None, name="tiny"):
    """Return a data set that downloads from a file next to the cache."""
    source = tmp_path / "source" / f"{name}.tseda"
    source.parent.mkdir(exist_ok=True)
    source.write_bytes(content)
    return Dataset(
        name=name,
        filename=f"{name}.tseda",
        url=source.as_uri(),
        sha256=sha256 or hashlib.sha256(CONTENT).hexdigest(),
        size=len(content),
        doi="10.0000/none",
        license="CC0",
        description="A test data set.",
    )


def test_the_monkeyflower_data_set_is_registered():
    dataset = DATASETS["monkeyflower"]
    assert dataset.doi == "10.5281/zenodo.25282768"
    assert dataset.license == "CC-BY-4.0"
    assert dataset.url.startswith("https://zenodo.org/")
    assert len(dataset.sha256) == 64
    assert dataset.filename.endswith(".tseda")


def test_the_gene_annotation_is_registered():
    dataset = DATASETS["monkeyflower-genes"]
    assert dataset.url.startswith("http://mimubase.org/")
    assert len(dataset.sha256) == 64
    assert dataset.size == 34294234
    # Read by suffix, as `read_annotations` does.
    assert dataset.filename.endswith(".gff")
    assert dataset.doi is None
    assert dataset.source == "mimubase.org"


def test_a_data_set_is_downloaded_into_the_directory(tmp_path):
    dataset = make_dataset(tmp_path)
    path = fetch(dataset, tmp_path / "cache")
    assert path == tmp_path / "cache" / "tiny.tseda"
    assert path.read_bytes() == CONTENT
    assert sha256_of(path) == dataset.sha256


def test_the_directory_is_made_when_needed(tmp_path):
    path = fetch(make_dataset(tmp_path), tmp_path / "a" / "b")
    assert path.exists()


def test_a_data_set_that_is_there_is_not_downloaded_again(tmp_path):
    dataset = make_dataset(tmp_path)
    calls = []
    fetch(dataset, tmp_path / "cache", on_download=calls.append)
    fetch(dataset, tmp_path / "cache", on_download=calls.append)
    assert calls == [dataset]


def test_a_file_with_another_hash_is_never_replaced(tmp_path):
    dataset = make_dataset(tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "tiny.tseda").write_bytes(b"my own work")
    calls = []
    with pytest.raises(ValueError, match="move or remove it"):
        fetch(dataset, cache, on_download=calls.append)
    assert calls == []
    assert [p.name for p in cache.iterdir()] == ["tiny.tseda"]
    assert (cache / "tiny.tseda").read_bytes() == b"my own work"


def test_a_download_with_the_wrong_hash_is_refused_and_leaves_no_file(
    tmp_path,
):
    dataset = make_dataset(tmp_path, content=b"something else")
    with pytest.raises(ValueError, match="not the registered"):
        fetch(dataset, tmp_path / "cache")
    assert list((tmp_path / "cache").iterdir()) == []


def test_a_download_larger_than_registered_is_stopped(tmp_path):
    dataset = replace(make_dataset(tmp_path), size=3)
    with pytest.raises(ValueError, match="larger than the registered 3"):
        fetch(dataset, tmp_path / "cache")
    assert list((tmp_path / "cache").iterdir()) == []


def test_a_download_leaves_another_downloads_partial_file_alone(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    other = cache / "tiny.tseda.part"
    other.write_bytes(b"half of another download")
    path = fetch(make_dataset(tmp_path), cache)
    assert path.read_bytes() == CONTENT
    assert other.read_bytes() == b"half of another download"
    assert sorted(p.name for p in cache.iterdir()) == [
        "tiny.tseda",
        "tiny.tseda.part",
    ]


def test_a_missing_source_raises_an_os_error(tmp_path):
    dataset = make_dataset(tmp_path)
    (tmp_path / "source" / "tiny.tseda").unlink()
    with pytest.raises(OSError, match=r"tiny\.tseda"):
        fetch(dataset, tmp_path / "cache")
    assert list((tmp_path / "cache").iterdir()) == []


def test_an_unknown_name_is_refused():
    with pytest.raises(ValueError, match="Unknown data set 'nope'"):
        fetch("nope")


def test_a_name_in_the_registry_is_found(tmp_path, monkeypatch):
    dataset = make_dataset(tmp_path)
    monkeypatch.setitem(DATASETS, "tiny", dataset)
    assert fetch("tiny", tmp_path / "cache").read_bytes() == CONTENT


def test_the_directory_can_be_chosen_with_an_environment_variable(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TSEDA_DATA_DIR", str(tmp_path / "chosen"))
    assert datasets.default_directory() == tmp_path / "chosen"
    path = fetch(make_dataset(tmp_path))
    assert path.parent == tmp_path / "chosen"


def test_the_default_directory_is_in_the_user_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("TSEDA_DATA_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert datasets.default_directory() == tmp_path / "tseda"
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert datasets.default_directory() == tmp_path / ".cache" / "tseda"
