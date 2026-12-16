"""Tests for the command line interface."""

import pytest
from click.testing import CliRunner

from tseda import __main__ as cli_module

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
