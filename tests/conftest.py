import os

import panel as pn
import pytest
import tskit
from click.testing import CliRunner

from tseda import datastore, model

dirname = os.path.abspath(os.path.dirname(__file__))

PORT = [6000]


@pytest.fixture
def port():
    PORT[0] += 1
    return PORT[0]


@pytest.fixture(autouse=True)
def server_cleanup():
    """
    Clean up server state after each test.
    """
    try:
        yield
    finally:
        pn.state.reset()


def _treesfile(param):
    typedict = {
        "trees": "test.trees",
        "tszip": "test.trees.tsz",
        "tseda": "test.trees.tseda",
        "tsdate.tseda": "test.trees.tsdate.tseda",
    }
    return os.path.join(dirname, "data", typedict[param])


@pytest.fixture(params=["trees", "tszip"], scope="session")
def treesfile(request):
    return _treesfile(request.param)


@pytest.fixture(params=["tseda", "tsdate.tseda"], scope="session")
def tsedafile(request):
    return _treesfile(request.param)


@pytest.fixture(scope="session")
def ts():
    return tskit.load(_treesfile("trees"))


@pytest.fixture(params=["tseda", "tsdate.tseda"], scope="session")
def tsm(request):
    return model.TSModel(_treesfile(request.param))


@pytest.fixture
def ds(tsm):
    return datastore.DataStore(tsm=tsm)


@pytest.fixture(scope="function")
def runner():
    """Base client runner."""
    return CliRunner()
