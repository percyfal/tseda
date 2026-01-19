import json

import pytest

from tseda import metadata as metadata_module


class MetadataObject:
    def __init__(self, data):
        self.metadata = data


@pytest.fixture
def data():
    return {
        "common.name": "human",
        "genus": "Homo",
        "population": "CEU",
        "species": "Homo sapiens",
    }


@pytest.fixture
def md(request, data):
    data = json.dumps(data)
    if request.param == "encoded":
        return data.encode()
    elif request.param == "plain":
        return data


@pytest.fixture
def mdobj(request, md):
    if request.param:
        return MetadataObject(md)
    return md


@pytest.mark.parametrize("md", ["plain", "encoded"], indirect=True)
@pytest.mark.parametrize("mdobj", [True, False], indirect=True)
def test_decode_metadata(mdobj, data):
    parsed = metadata_module.decode_metadata(mdobj)
    assert parsed == data


@pytest.mark.parametrize("md", ["plain", "encoded"], indirect=True)
@pytest.mark.parametrize("mdobj", [True, False], indirect=True)
def test_parse_metadata(mdobj):
    parsed = metadata_module.parse_metadata(
        mdobj, metadata_module.RE_SAMPLE_SET_NAME
    )
    assert parsed == "CEU"
