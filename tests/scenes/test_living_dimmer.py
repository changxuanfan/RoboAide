"""Living-room and apartment dimmer defaults and physical controls."""

import math

import mujoco
import pytest

from benchmark.home import bindings
from benchmark.home import room as home
from benchmark.s03 import room as living
from robocare.behaviors import World

KNOB = "shell_switch_panel_living_2_knob"


def _model(name):
    model = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody>
        <body><joint name="{name}" range="0 270"/><geom size=".02"/></body>
        <body><joint name="push" type="slide" range="0 .01"/><geom size=".02"/></body>
    </worldbody></mujoco>""")
    return model, mujoco.MjData(model)


@pytest.mark.parametrize("apartment", [False, True])
def test_living_dimmer_starts_at_full_power_and_still_turns(apartment):
    name = ("s03/" if apartment else "") + KNOB
    m, d = _model(name)
    if apartment:
        home._opening_state(m, d, {}, {}, time="day", lights="all_on")
    else:
        living.apply_joint_defaults(m, d)
    rows = [
        dict(type="DetentIndex", name="dial", bind=dict(joint=name), params=dict(count=36)),
        dict(type="SpringReturnButton", name="button", bind=dict(joint="push")),
        dict(
            type="Lamp",
            name="pendant",
            bind=dict(button="button.press_count", dim="dial.angle_deg", light="lens"),
            params=dict(dim_min=0.1, dim_max=270.0, initial_on=True),
        ),
    ]
    w = World(m, d, rows)
    bindings.prime(w)
    assert w.behaviors["dial"].s["clicks"] == 0
    assert w.behaviors["pendant"].s["brightness"] == pytest.approx(1.0)
    for angle, expected in [(0, 0.1), (135, 0.55), (270, 1.0)]:
        d.joint(name).qpos[0] = math.radians(angle)
        bindings.prime(w)
        assert w.behaviors["pendant"].s["brightness"] == pytest.approx(expected)


def test_dimmer_respects_non_daytime_and_explicit_openings():
    m, d = _model(KNOB)
    living.apply_joint_defaults(m, d, time="night")
    assert d.joint(KNOB).qpos[0] == 0.0
    living.apply_joint_defaults(m, d, {KNOB: 0.7})
    assert d.joint(KNOB).qpos[0] == 0.7
    m, d = _model("s03/" + KNOB)
    home._opening_state(m, d, {}, {}, time="day", lights="one_on:porch_lantern")
    assert d.joint("s03/" + KNOB).qpos[0] == 0.0
