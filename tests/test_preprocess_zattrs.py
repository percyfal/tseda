"""Preprocessing writes the data version without a warning."""

import warnings
import zipfile

import tskit
import tszip
import zarr

from tseda import preprocess
from tseda.model import TSEDA_DATA_VERSION


def preprocess_balanced_tree(directory):
    """Preprocess a small tree sequence and return the output path."""
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    tszip_path = directory / "balanced.trees.tsz"
    tszip.compress(ts, tszip_path)
    output_path = directory / "balanced.trees.tseda"
    preprocess.preprocess(tszip_path, output_path)
    return output_path


def test_preprocess_gives_no_duplicate_name_warning(tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        preprocess_balanced_tree(tmp_path)
    messages = [str(warning.message) for warning in caught]
    assert not [m for m in messages if "Duplicate name" in m]


def test_the_data_version_is_still_written_and_read(tmp_path):
    output_path = preprocess_balanced_tree(tmp_path)
    with zarr.ZipStore(output_path, mode="r") as store:
        attrs = dict(zarr.open_group(store, mode="r").attrs)
    assert attrs["tseda"] == {"data_version": TSEDA_DATA_VERSION}
    # The file is still a tszip file.
    assert tszip.load(output_path).num_samples == 4


def test_the_last_zattrs_entry_holds_all_attributes(tmp_path):
    # The superseded entries stay in the zip file; readers use the last.
    output_path = preprocess_balanced_tree(tmp_path)
    with zipfile.ZipFile(output_path) as archive:
        last = archive.getinfo(".zattrs")
        text = archive.read(last).decode()
    assert "format_name" in text
    assert "data_version" in text
