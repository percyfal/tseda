"""Test that the package has no placeholder text left."""

from pathlib import Path

import tseda

SOURCES = sorted(Path(tseda.__file__).parent.rglob("*.py"))


def test_there_are_sources_to_search():
    assert any(path.name == "stats.py" for path in SOURCES)


def test_no_module_has_lorem_ipsum_text():
    found = [
        path.name
        for path in SOURCES
        if "lorem ipsum" in path.read_text().lower()
    ]
    assert found == []
