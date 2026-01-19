import json

import numpy as np
import pytest
import tskit

from tseda import config, model


def test_sample_set(ts):
    pop = ts.population(0)
    ss = model.SampleSet(ts.population(0))
    assert ss.name == json.loads(pop.metadata.decode())["population"]
    ss.name = "test"
    assert ss.name == "test"
    assert ss.predefined is False
    assert ss.color == config.COLORS[pop.id % len(config.COLORS)]


def test_sample_set_init(ts):
    for pop in ts.populations():
        ss = model.SampleSet(pop)
        assert ss is not None
        assert ss.name == json.loads(pop.metadata.decode())["population"]
        assert ss.color == ss.colormap[pop.id]
    ss = model.SampleSet(tskit.Population(0, json.dumps({"name": "test"})))
    assert ss is not None
    assert ss.id == 0
    assert ss.name == "test"
    ss = model.SampleSet(tskit.Population(0, {"name": "test"}))
    assert ss.name == "test"


def test_individual(ts):
    ind = model.Individual(individual=ts.individual(0))
    assert ind is not None
    assert ind.id == 0
    assert ind.population == 1
    assert ind.metadata is not None
    np.testing.assert_equal(ind.samples, [0, 1])
    assert ind.longitude == json.loads(ind.metadata.decode()).get("longitude")
    assert ind.latitude == json.loads(ind.metadata.decode()).get("latitude")
    assert ind.name == json.loads(ind.metadata.decode()).get("name")
    with pytest.raises(TypeError):
        ind = model.Individual()


def test_two_ind(ts):
    i1 = model.Individual(individual=ts.individual(0))
    i2 = model.Individual(individual=ts.individual(1))
    assert i1.id != i2.id
    with pytest.raises(AssertionError):
        np.testing.assert_equal(i1.samples, i2.samples)
    assert i1.population == i2.population
    assert i1.name != i2.name
    assert i1.longitude != i2.longitude
    assert i1.latitude != i2.latitude


def test_update_individual_sample_set(ds):
    pass


def test_toggle_individual(ds):
    pass


def test_gnn(ds):
    pass


def test_get_samples(ds):
    pass


def test_get_individuals(ds):
    pass


def test_sample_sets_view(ds):
    pass


def test_make_sample_sets(ds):
    pass


def test_get_sample_sets(ds):
    pass
