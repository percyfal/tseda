"""Conftest file for doctest"""

import importlib

import tskit
from pytest import fixture

from tseda import model

fn = importlib.resources.files("tseda.tests") / "test.trees"


@fixture
def treesfile():
    return fn


@fixture
def ts(treesfile):
    return tskit.load(treesfile)


@fixture
def tsm(ts):
    return model.TSEdaModel(ts)
