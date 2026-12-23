"""Transitions controlled by one device input at a time."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from benchmark.objects.lounge.intercom import Intercom
from benchmark.objects.microwave import MicrowaveOven
from roboaide.behaviors import World
from roboaide.behaviors.devices import ElectricKettle, FanHeater
from roboaide.behaviors.fields import HeatField


def test_microwave_fault_latches_even_after_load_moves_outside_detection():
    oven = MicrowaveOven("oven", dict(metal=["fork"]))
    oven._bind = dict(items=["fork"])
    oven.setup(dict(dial=dict(range=(0.0, 1.0))))
    pos = np.zeros(3)
    inp = dict(
        dial=0.1, start=True, stop=False, door_open=False, cavity=(np.zeros(3), np.eye(3)), items=[(pos, np.eye(3))]
    )
    oven.step(inp, 0.001)
    s = oven.s
    assert s["metal_fault"] and not s["running"]
    pos[0] = 0.5
    inp["start"] = False
    oven.step(inp, 0.001)
    inp["start"] = True
    out = oven.step(inp, 0.001)
    assert (s["mode"], s["metal_fault"], s["running"], s["energy_j"], out["turntable"]) == (
        "metal_fault",
        True,
        False,
        0.0,
        0.0,
    )
    inp.update(start=False, door_open=True)
    oven.step(inp, 0.001)
    assert not s["metal_fault"]
    inp.update(start=True, door_open=False)
    oven.step(inp, 0.001)
    assert s["running"]


@pytest.mark.parametrize("scan_idle", [False, True])
def test_unseated_heater_filter_trips_protection(scan_idle):
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="heater"/></worldbody></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    h = FanHeater("heater", dict(scan_idle=scan_idle, overheat_s=0.1))
    h.f["heat"] = HeatField({}, SimpleNamespace(model=m, data=d))
    h.setup(dict(thermo=dict(range=(0.0, 1.0), qpos0=0.0, limited=True), outlet=dict(body="heater")))
    inp = dict(outlet=(np.zeros(3), np.eye(3)), tip=0.01, thermo=1.0, mode=3, filter=0.0)
    h.step(inp, 0.05)
    assert h.s["heating"] and not h.s["blocked"]
    inp["filter"] = 0.08
    h.step(inp, 0.05)
    h.step(inp, 0.05)
    s = h.s
    assert (s["filter_seated"], s["blocked"], s["overheat"], s["output_w"]) == (False, True, True, 0.0)
    assert h.f["heat"].s["P"]["room_air|heater"] == 0.0


def test_kettle_requires_continuous_boiling_after_manual_switch_off():
    w = empty()
    k = ElectricKettle("kettle", dict(volume_l=0.3, temp_c=99.6, boil_hold_s=0.03))
    k.f, k._bind = w.fields, {}
    k.setup(
        dict(
            lever=dict(range=(0.0, 1.0), qpos0=0.0, limited=True, damping=5.0, inertia=1.0),
            dt=0.001,
            opening=dict(body="world", pos=np.zeros(3), mat=np.eye(3)),
        )
    )
    inp = dict(opening=(np.zeros(3), np.eye(3)))
    for step, lever in enumerate([1, 1, 0, 1], 1):
        w.fields["heat"].set_temp("kettle", 99.6 if lever else 22.0)
        w.data.time = step * 0.01
        k.step(dict(inp, lever=lever, t=w.data.time), 0.01)
    assert (k.s["boil_count"], k.s["heating"]) == (0, True)
    for step in [5, 6]:
        w.data.time = step * 0.01
        k.step(dict(inp, lever=1, t=w.data.time), 0.01)
    assert k.s["boil_count"] == 1 and not k.s["heating"]
    assert [e["t"] for e in w.fields["sound"].events()] == [0.01, 0.03, 0.04, 0.06]


def test_intercom_incoming_call_keeps_flags_consistent():
    b = Intercom("intercom", {})
    b.setup({})
    inp = dict(monitor=0, talk=0, unlock=0, t=0.01)
    b.step(inp, 0.01)
    b.command("ring", inp)
    inp.update(talk=1, t=0.02)
    b.step(inp, 0.01)
    assert b.s["talking"]
    b.command("ring", inp)
    assert b.s["talking"] == (b.s["state"] == "talking")
    assert b.s["ringing"] == (b.s["state"] == "ringing")
    inp.update(t=32.0)
    b.step(inp, 0.01)
    assert b.s["talking"] == (b.s["state"] == "talking")


def empty():
    m = mujoco.MjModel.from_xml_string("<mujoco/>")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return World(m, d, [])
