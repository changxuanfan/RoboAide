"""A room's rule file decides its physics, so a damaged one must stop the build."""

import json

import pytest

from robocare import paths
from robocare.physics import table_rules


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", str(tmp_path))
    path = tmp_path / "benchmark/s01/data/room_state.json"
    path.parent.mkdir(parents=True)
    return path


def test_missing_file_or_entry_means_no_rules(state):
    assert table_rules.room_rules("s01") == []
    state.write_text("{}")
    assert table_rules.room_rules("s01") == []
    state.write_text(json.dumps(dict(physics_rules="all")))
    assert table_rules.room_rules("s01") == sorted(table_rules.ALL)


@pytest.mark.parametrize("text", ["{", "[]", '{"physics_rules": ["typo"]}'])
def test_damaged_file_is_an_error(state, text):
    state.write_text(text)
    with pytest.raises(ValueError):
        table_rules.room_rules("s01")
