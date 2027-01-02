"""Apartment fields retain the primary aliases and independent regional measurements."""

import mujoco
import pytest

from benchmark.home.adapter import Apartment
from robocare.behaviors import World


@pytest.mark.parametrize("order", [("s01", "s02", "home"), ("home", "s02", "s01")])
def test_home_does_not_mask_primary_with_empty_shared_controller_fields(order):
    m = mujoco.MjModel.from_xml_string("<mujoco/>")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    worlds = {key: World(m, d, [], fields={"clock": {"start": "18:30" if key == "s02" else "07:12"}}) for key in order}
    for key, t, lux in (("s01", 27.0, 180.0), ("s02", 24.0, 75.0)):
        w = worlds[key]
        light = w.fields["light"]
        light.add_lamp("bulb", {"room": lux})
        light.set_level("bulb", 1.0)
        light.step(0.0, 0.0)
        w.fields["heat"].set_temp("room_air", t)
    household = Apartment(worlds)
    obs = household.observables()
    assert obs["@light.room.lux"] == 180.0
    assert obs["@heat.room_air.temp_c"] == 27.0
    assert obs["@light.s02/room.lux"] == 75.0
    assert obs["@heat.s02/room_air.temp_c"] == 24.0
    assert obs["@clock.s02/time_text"] == "18:30"
    for room in ("s01", "s02"):
        worlds[room].fields["sound"].emit(room, "click")
    household.step()
    assert [s["seq"] for s in household.fields["sound"].events()] == [1, 2]


def test_room_specific_bathroom_alias_remains_owned_by_bathroom():
    m = mujoco.MjModel.from_xml_string("<mujoco/>")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    bedroom = World(m, d, [], fields={"light": {"zones": ["room", "bath"]}})
    bathroom = World(m, d, [], fields={"light": {"zones": ["bath"]}})
    bathroom.fields["light"].s["lux"]["bath"] = 374.7
    home = Apartment(dict(s01=bedroom, s04=bathroom, home=World(m, d, [])))
    assert home.observables()["@light.bath.lux"] == 374.7
