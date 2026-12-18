"""Live RGB and the reviewer strip see different subsets of the same sample."""
from types import SimpleNamespace as NS
from unittest.mock import patch

from roboaide.harness import records
from roboaide.render.visual_channels import frame_reader, recorded_state
from tools.motion_preview import _VisualPlayback


def test_recording_tracks_heat_after_restore_without_exposing_nodes_to_cameras():
    fields = {'heat': NS(fixed={'building'}, s={'T': {'building': 22., 'cup': 41.248}})}
    sim = NS(fields=fields, visual_state={'emission:lamp': 1})
    b = NS(sim=sim)
    read = frame_reader(b)
    assert read() == {'emission:lamp': 1, 'temperature:cup': 41.2}
    assert recorded_state(b) == {'emission:lamp': 1}
    fields['heat'].s = {'T': {'cup': 40.86, 'building': 22}}
    assert read()['temperature:cup'] == 40.9


def test_room_names_and_visual_deltas_are_independent():
    def room(name, t):
        return NS(fields={'heat': NS(fixed=set(), s={'T': {'room_air': 20, name: t}})})
    sim = NS(rooms={'s01': room('cup', 40.), 's02': room('s02/cup', 45.)}, visual_state={})
    read = frame_reader(NS(sim=sim))
    initial = read()
    assert initial == {'temperature:s01/cup': 40., 'temperature:s02/cup': 45.,
                       'temperature:s01/room_air': 20., 'temperature:s02/room_air': 20.}
    delta = {'change': {'temperature:s01/cup': 39.8, 'text:display': 'OK'}}
    changed = records.visual_update(initial, delta)
    rows = iter([{'t': 1., 'state': initial}, {'t': 1.05, 'state': changed}])
    with patch.object(_VisualPlayback, '_read', return_value=rows):
        playback = _VisualPlayback(sim, 'unused')
        playback.advance(1.)
        assert playback.visual_state == {}
        assert playback.temperatures['s01/cup'] == 40.
        playback.advance(1.05)
        assert playback.visual_state == {'text:display': 'OK'}
        assert playback.temperatures['s01/cup'] == 39.8
        assert playback.temperatures['s02/cup'] == 45.


def test_single_tap_changes_do_not_duplicate_other_water_volumes():
    key = "liquid:shapes"
    bath = dict(shape="body", name="tub", height=.1)
    sink = dict(shape="body", name="basin", height=.2)
    original = {key: [bath, sink]}
    new = {key: [bath, dict(sink, height=.25)]}
    row = dict(change=new.copy())
    records._liquid_changes(original, row)
    assert row == dict(change={}, liquid=[[1, {"height": .25}]])
    assert records.visual_update(original, row) == new
    assert original[key][1]["height"] == .2
    for changed in ([], [sink], [sink, bath], [bath, dict(sink, kind="water")]):
        row = dict(change={key: changed})
        records._liquid_changes(original, row)
        assert "liquid" not in row
        assert records.visual_update(original, row)[key] == changed


def test_invalid_liquid_delta_cannot_address_another_volume():
    import pytest
    before = {"liquid:shapes": [dict(name="basin", height=1.)]}
    for changes in ([[-1, {"height": .2}]], [[1, {}]], [[0, {"name": "cup"}]],
                    [[0, {"height": .2}], [0, {"height": .5}]], [[0, {"new_field": True}]]):
        with pytest.raises(records.RunModeError):
            records.visual_update(before, dict(change={}, liquid=changes))
