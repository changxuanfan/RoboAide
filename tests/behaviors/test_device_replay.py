"""Public World.command must see the snapshot's sampled inputs before the next step."""

from types import SimpleNamespace

import mujoco
import pytest

from benchmark.home.adapter import Apartment
from benchmark.objects.lounge.intercom import Intercom
from robocare.behaviors import World
from robocare.harness.backend import MujocoBackend


def controls():
    m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".001"/><worldbody>
    <body name="hand"><joint name="shift" type="slide" axis="1 0 0" range="0 1"/><geom size=".02"/></body>
    <body name="key"><joint name="push" type="slide" range="0 .01"/><geom size=".01" pos="0 .2 0"/></body>
    </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    d.joint("shift").qpos[0] = 0.5
    mujoco.mj_forward(m, d)
    rows = [
        dict(name="key", type="SpringReturnButton", bind=dict(joint="push")),
        dict(name="entry", type=Intercom.__name__, bind={k: "key.press_count" for k in ("talk", "unlock", "monitor")}),
        dict(name="screen", type="Display", params=dict(measure_s=0.2)),
        dict(
            name="bin",
            type="Inventory",
            params=dict(compartments={"cell": {"pill": 2}}),
            bind=dict(access={"cell": "mouth"}, takers={"robot": "finger"}),
        ),
    ]
    return World(m, d, rows, frames=dict(mouth=dict(body="world"), finger=dict(body="hand")))


def advance(w, n):
    mujoco.mj_forward(w.model, w.data)
    for _ in range(n):
        w.data.time += w.dt
        w.step()


def branch(w, api):
    advance(w, 53)
    if api == "home":
        sim = Apartment({"s01": w})
        save, restore = sim.capture_state, sim.restore_state
    elif api == "backend":
        b = MujocoBackend("test", w.model, w.data, w, SimpleNamespace(set_robot_geoms=lambda _: None), None)
        b.attach_robot(SimpleNamespace(geoms=lambda: [], capture_state=lambda: {}, restore_state=lambda _: None))
        save, restore = b.capture, b.restore
    else:
        save, restore = w.capture_state, w.restore_state
    st = save()
    w.data.joint("shift").qpos[0] = 0
    advance(w, 300)
    restore(st)


@pytest.mark.parametrize("api", ["room", "home", "backend"])
def test_first_command_after_restore_obeys_sampled_clock_and_deadline(api):
    w = controls()
    branch(w, api)
    assert w.command("entry", "ring")["ok"]
    assert w.command("screen", "measure")["ok"]
    deadlines = (w.behaviors["entry"].s["_ring_until"], w.behaviors["screen"].s["_done"])
    assert deadlines == pytest.approx((30.053, 0.25))
    advance(w, 247)
    assert w.observables()["screen.reading_count"] == 1


@pytest.mark.parametrize("api", ["room", "home", "backend"])
def test_first_take_after_restore_checks_original_reach(api):
    w = controls()
    branch(w, api)
    out = w.command("bin", "take", compartment="cell")
    assert (out["reason"], w.observables()["bin.total"]) == ("out_of_reach", 2)
    w.data.joint("shift").qpos[0] = 0
    advance(w, 10)
    assert w.command("bin", "take", compartment="cell")["ok"]


def test_ratchet_release_engage_and_restore_move_the_physical_stop():
    import math

    from robocare.behaviors.library.counting_sorting import Ratchet

    m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".001" integrator="discrete"/>
        <worldbody><body><joint name="j"/><geom size=".1" mass="1"/></body></worldbody>
    </mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    w = World(m, d, [dict(name="pawl", type=Ratchet.__name__, bind=dict(joint="j", limit="j"))])
    d.qpos[0] = 0.55
    w.step()
    assert m.jnt_range[0, 0] == pytest.approx(math.radians(29))
    snapshot = w.capture_state()
    assert w.command("pawl", "release")["ok"] and not m.jnt_limited[0]
    d.qvel[0] = -1.0
    for _ in range(200):
        mujoco.mj_step(m, d)
        w.step()
    assert d.qpos[0] == pytest.approx(0.35)
    assert w.command("pawl", "engage")["ok"] and m.jnt_limited[0]
    assert m.jnt_range[0, 0] == pytest.approx(math.radians(-1))
    assert w.command("pawl", "release")["ok"]
    w.restore_state(snapshot)
    assert m.jnt_limited[0] and m.jnt_range[0, 0] == pytest.approx(math.radians(29))
    d.qpos[0] = 1.15
    w.step()
    assert m.jnt_range[0, 0] == pytest.approx(math.radians(59))


def test_laundry_does_not_recount_stationary_water_as_mass_change():
    from unittest.mock import Mock

    import numpy as np

    from robocare.behaviors.library.laundry_and_plants import LaundryLoad

    m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <body name="shirt"><freejoint/><geom size=".1" mass=".2"/></body>
    </worldbody></mujoco>""")
    world = SimpleNamespace(model=m, wake=Mock())
    load = LaundryLoad("load", dict(names=["shirt"], dry_kg=[0.2], absorb=[1.0]))
    load.f["liquid"] = SimpleNamespace(world=world)
    load.setup(dict(items=[dict(name="shirt")]))
    inp = dict(drum=(np.zeros(3), np.eye(3)), items=[(np.zeros(3), None)], washing=False, conc=0.0, spin=0.0)
    weight = load.step(dict(inp, water=4.0), load.every_s)["mass"][0][0]
    assert 0.2 < weight < 0.201
    for _ in range(410):
        assert load.step(dict(inp, water=0.0), load.every_s)["mass"][0][0] == weight
    world.wake.assert_not_called()
    for _ in range(150):
        load.step(dict(inp, water=4.0), load.every_s)
    world.wake.assert_called_once()
