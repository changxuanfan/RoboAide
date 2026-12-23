"""Liquid and inventory commands and their downstream fields."""
import mujoco
import pytest

from roboaide.behaviors import World


def fixed(rows):
    m = mujoco.MjModel.from_xml_string('''<mujoco>
    <option timestep=".001"/>
    <worldbody><body><joint name="valve" type="slide" range="0 1"/><geom size=".01"/></body></worldbody>
    </mujoco>''')
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    frames = dict(tank=dict(body="world",pos=[0.,0.,.2]), cup=dict(body="world",pos=[0.,0.,.1]),
                  tip=dict(body="world",pos=[0.,0.,.3]), spout=dict(body="world",pos=[0.,0.,.11]),
                  inverted=dict(body="world",pos=[0.,0.,.2],quat=[0.,1.,0.,0.]))
    return World(m, d, rows, frames=frames, fields={"liquid":dict(grid=False)})


def tick(w, count=10):
    for _ in range(count):
        w.data.time += w.dt
        w.step()


CUP = dict(name="cup",type="LiquidContainer",bind=dict(opening="cup"))


def test_tap_excludes_tank_and_keeps_composition_and_properties():
    w = fixed([dict(name="tank",type="LiquidContainer",bind=dict(opening="tank")),
               dict(name="tap",type="Faucet",bind=dict(outlet="tip",valve="valve"), params=dict(from_container="tank")),
               CUP])
    lq = w.fields["liquid"]
    lq.add("tank", .001, temp_c=55., kind="tea", attrs={"steep_s": 22.})
    w.data.joint("valve").qpos[0] = 1.
    tick(w)
    assert w.observables()["tap.into"] == "cup"
    assert lq.volume("tank") == 0
    assert lq.volume("cup") == pytest.approx(.001)
    assert lq.contents("cup") == ({"tea": .001}, {"steep_s": 22.})
