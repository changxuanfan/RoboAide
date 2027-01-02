"""Liquid and inventory commands and their downstream fields."""

import mujoco
import pytest

from robocare.behaviors import World


def fixed(rows):
    m = mujoco.MjModel.from_xml_string("""<mujoco>
    <option timestep=".001"/>
    <worldbody><body><joint name="valve" type="slide" range="0 1"/><geom size=".01"/></body></worldbody>
    </mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    frames = dict(
        tank=dict(body="world", pos=[0.0, 0.0, 0.2]),
        cup=dict(body="world", pos=[0.0, 0.0, 0.1]),
        tip=dict(body="world", pos=[0.0, 0.0, 0.3]),
        spout=dict(body="world", pos=[0.0, 0.0, 0.11]),
        inverted=dict(body="world", pos=[0.0, 0.0, 0.2], quat=[0.0, 1.0, 0.0, 0.0]),
    )
    return World(m, d, rows, frames=frames, fields={"liquid": dict(grid=False)})


def tick(w, count=10):
    for _ in range(count):
        w.data.time += w.dt
        w.step()


CUP = dict(name="cup", type="LiquidContainer", bind=dict(opening="cup"))


def test_tap_excludes_tank_and_keeps_composition_and_properties():
    w = fixed(
        [
            dict(name="tank", type="LiquidContainer", bind=dict(opening="tank")),
            dict(name="tap", type="Faucet", bind=dict(outlet="tip", valve="valve"), params=dict(from_container="tank")),
            CUP,
        ]
    )
    lq = w.fields["liquid"]
    lq.add("tank", 0.001, temp_c=55.0, kind="tea", attrs={"steep_s": 22.0})
    w.data.joint("valve").qpos[0] = 1.0
    tick(w)
    assert w.observables()["tap.into"] == "cup"
    assert lq.volume("tank") == 0
    assert lq.volume("cup") == pytest.approx(0.001)
    assert lq.contents("cup") == ({"tea": 0.001}, {"steep_s": 22.0})


def test_open_dry_tap_detects_refill_without_valve_motion():
    w = fixed(
        [
            dict(name="tank", type="LiquidContainer", bind=dict(opening="tank")),
            dict(name="tap", type="Faucet", bind=dict(outlet="tip", valve="valve"), params=dict(from_container="tank")),
            CUP,
        ]
    )
    field = w.fields["liquid"]
    tick(w, 30)
    w.data.joint("valve").qpos[0] = 1.0
    tick(w, 30)
    assert not w.behaviors["tap"].s["flowing"]
    field.add("tank", 0.004, 42.0)
    tick(w)
    assert field.volume("cup") == pytest.approx(0.001)
    w.data.joint("valve").qpos[0] = 0.0
    tick(w, 30)
    assert not w.behaviors["tap"].s["flowing"]
    assert field.volume("cup") == pytest.approx(0.001)


def test_stationary_vessel_tracks_field_edits_restore_and_visual_state():
    w = fixed([CUP])
    field = w.fields["liquid"]
    b = w.behaviors["cup"]
    tick(w, 30)
    saved = w.capture_state()
    field.add("cup", 0.012, 42.0, kind="tea", attrs={"steep_s": 12.0})
    tick(w, 20)
    assert b.s["mix_ml"] == {"tea": 12.0}
    assert b.s["attrs"] == field.contents("cup")[1]
    field.heat.set_temp("cup", 47.0)
    field.s["c"]["cup"]["pos"][0] = 4.0
    field.s["c"]["cup"]["attrs"]["steep_s"] = 14.0
    b.s["mix_ml"].clear()
    tick(w)
    assert b.s["temp_c"] == 47.0
    assert b.s["attrs"]["steep_s"] == 14.0
    assert b.s["mix_ml"] == {"tea": 12.0}
    assert field.s["c"]["cup"]["pos"][0] == 0.0
    w.restore_state(saved)
    tick(w)
    assert b.s["volume_l"] == 0.0
    assert w.timeline.state["value:cup.level"] == 0.0
