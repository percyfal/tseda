import json

import numpy as np
import pytest
import tskit

from tseda import model


@pytest.fixture(params=["json", "dict"])
def population(request):
    md = {"population": "test"}
    if request.param == "json":
        md = json.dumps(md)
    return tskit.Population(0, md)


def verify_sample_set(pop):
    """
    Verifies the SampleSet model object created from a tskit Population.
    """
    ss = model.SampleSet(pop)
    assert ss.id == pop.id
    if isinstance(pop.metadata, bytes):
        assert ss.name == json.loads(pop.metadata.decode())["population"]
    elif isinstance(pop.metadata, dict):
        assert ss.name == pop.metadata["population"]
    assert ss.predefined is False
    assert ss.color == ss.colormap[pop.id]
    assert ss.color == model.config.COLORS[pop.id % len(model.config.COLORS)]
    ss.name = "new_name"
    assert ss.name == "new_name"
    ss.predefined = True
    assert ss.predefined is True


def verify_individual(individual):
    """
    Verifies the Individual model object created from a tskit Individual.
    """
    ind = model.Individual(individual=individual)
    assert ind is not None
    assert ind.id == individual.id
    assert ind.population == individual.population
    assert ind.metadata is not None
    np.testing.assert_equal(ind.samples, individual.nodes)
    if isinstance(individual.metadata, bytes):
        md = json.loads(individual.metadata.decode())
    elif isinstance(individual.metadata, dict):
        md = individual.metadata
    assert ind.name == md["name"]
    if not np.isnan(md["longitude"]):
        assert ind.longitude == md["longitude"]
    else:
        assert np.isnan(ind.longitude)
    if not np.isnan(md["latitude"]):
        assert ind.latitude == md["latitude"]
    else:
        assert np.isnan(ind.latitude)


def test_sample_set(ts):
    for pop in ts.populations():
        verify_sample_set(pop)
    with pytest.raises(TypeError):
        model.SampleSet()


def test_sample_set_metadata(population):
    verify_sample_set(population)


def test_individual(ts):
    for individual in ts.individuals():
        verify_individual(individual)
    with pytest.raises(TypeError):
        model.Individual()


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
