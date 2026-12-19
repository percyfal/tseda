"""Tests for the command line interface."""

import hashlib

import pytest
from click.testing import CliRunner

from tseda import __main__ as cli_module
from tseda import datasets

DATA = "tests/data/test.trees.tsdate.tseda"


@pytest.fixture
def served(monkeypatch):
    """Record the arguments of `pn.serve` instead of starting a server."""
    calls = []
    monkeypatch.setattr(cli_module, "TSModel", lambda path: object())
    monkeypatch.setattr(
        cli_module.pn, "serve", lambda *args, **kwargs: calls.append(kwargs)
    )
    return calls


@pytest.mark.parametrize(
    ("options", "show"),
    [([], False), (["--no-show"], False), (["--show"], True)],
)
def test_serve_opens_a_browser_only_when_asked(served, options, show):
    result = CliRunner().invoke(cli_module.cli, ["serve", DATA, *options])
    assert result.exit_code == 0, result.output
    assert served[0]["show"] is show


def test_example_downloads_the_data_set_and_prints_its_path(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.tseda"
    source.write_bytes(b"stand-in")
    tiny = datasets.Dataset(
        name="monkeyflower",
        filename="example.tseda",
        url=source.as_uri(),
        sha256=hashlib.sha256(b"stand-in").hexdigest(),
        size=8,
        doi="10.0000/none",
        license="CC0",
        description="A test data set.",
    )
    monkeypatch.setitem(datasets.DATASETS, "monkeyflower", tiny)
    folder = tmp_path / "cache"
    result = CliRunner().invoke(
        cli_module.cli, ["example", "--directory", str(folder)]
    )
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == str(folder / "example.tseda")
    assert "Downloading" in result.stderr
    assert "10.0000/none" in result.stderr
    again = CliRunner().invoke(cli_module.cli, ["example", "-d", str(folder)])
    assert "Downloading" not in again.stderr


def test_example_refuses_an_unknown_data_set():
    result = CliRunner().invoke(cli_module.cli, ["example", "nope"])
    assert result.exit_code != 0
    assert "monkeyflower" in result.output
