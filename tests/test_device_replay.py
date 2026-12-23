"""Public World.command must see the snapshot's sampled inputs before the next step."""

from types import SimpleNamespace

import mujoco
import pytest

from benchmark.home.adapter import Apartment
from benchmark.objects.lounge.intercom import Intercom
from roboaide.behaviors import World
from roboaide.harness.backend import MujocoBackend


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
