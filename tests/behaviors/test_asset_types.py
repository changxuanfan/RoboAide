"""Behaviour types are looked up by name, so a type that only the scene pack names looks unused in the source."""

import json
from pathlib import Path

import pytest

from robocare import paths
from robocare.behaviors import TYPES


@pytest.mark.skipif(not Path(paths.OBJECTS).is_dir(), reason="Requires the installed scene pack")
def test_every_behaviour_the_pack_names_is_registered():
    import benchmark.objects.components  # noqa: F401  household devices outside the library
    import robocare.behaviors.library  # noqa: F401

    missing = {}
    for path in Path(paths.OBJECTS).glob("*/object.json"):
        for row in json.loads(path.read_bytes()).get("bindings") or ():
            if row["type"] not in TYPES:
                missing.setdefault(row["type"], path.parent.name)
    assert not missing
